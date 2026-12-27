#!/usr/bin/env python3
"""Offline converter: model.safetensors (bf16, 18 GB) -> one engine weight file.

Streams tensor by tensor with plain reads; peak RSS is reported in RESULTS.md.
Format: see PLAN.md "Engine weight format". Usage:
  python tools/convert.py models/flung-8b out/flung8b.eng [--recipe recipe.json] [--gptq golden/quant/gptq]
      [--svdq out/svdq --svdq-ops attn.qkv,attn.proj,mlp.0,mlp.2] [--orbit] [--soloq out/soloq [--soloq-w8 5]] [--embed-int8]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

import orbit as O

MAGIC = b"FLUNGENG"
VERSION = 1
ALIGN = 256
GROUP = 128
FP16_MIN_SCALE = 2.0**-24  # smallest positive fp16 subnormal (~5.96e-8); 1e-8 underflows to 0 in fp16
STEPS_SETS = (32, 64)
# sampler constants from generation_flung.py (fixed, as trained)
T_MIN, SDE_GAMMA = 0.01, 5.0


# ---------------------------------------------------------------- safetensors (mmap, partial-file friendly)
class SafeTensors:
    def __init__(self, path: str):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.header.pop("__metadata__", None)
        self.base = 8 + n
        self.path = path
        self.size = os.path.getsize(path)

    def get(self, name: str) -> torch.Tensor:
        """fp32 copy of a bf16 tensor."""
        h = self.header[name]
        assert h["dtype"] == "BF16", (name, h["dtype"])
        a, b = h["data_offsets"]
        if self.base + b > self.size:
            raise RuntimeError(f"{name} not fully downloaded yet")
        with open(self.path, "rb") as f:  # plain reads, no mmap: RSS stays the real working set
            f.seek(self.base + a)
            raw = np.fromfile(f, dtype=np.uint16, count=(b - a) // 2).astype(np.int32) << 16
        return torch.from_numpy(raw.view(np.float32)).reshape(h["shape"])


# ---------------------------------------------------------------- quantization + fragment packing
def quantize_rtn(w: torch.Tensor, bits: int):
    """Asymmetric RTN, group 128 along K. w [N, K] fp32 -> q uint8 [N, K], s/m fp16 [K/128, N]; w ~ q*s + m."""
    n, k = w.shape
    g = w.view(n, k // GROUP, GROUP)
    lo, hi = g.amin(-1), g.amax(-1)
    qmax = (1 << bits) - 1
    s = ((hi - lo) / qmax).clamp(min=FP16_MIN_SCALE).half()
    m = lo.half()
    q = torch.round((g - m.float()[..., None]) / s.float()[..., None]).clamp(0, qmax).to(torch.uint8)
    return q.view(n, k), s.t().contiguous(), m.t().contiguous()


def dequant(q: torch.Tensor, s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    n, k = q.shape
    return (q.view(n, k // GROUP, GROUP).float() * s.t().float()[..., None] + m.t().float()[..., None]).view(n, k)


def pack_frags(v: torch.Tensor, bits: int) -> torch.Tensor:
    """[N, K] codes (uint8) or fp16 values -> bytes laid out per mma.m16n8k16 B fragment.

    Unit = 32 columns x 32 k; per lane (g = lane/4, tq = lane%4) 8 fragments f = ks*4 + nf with
    column n = nf*8 + g and values b0,b1,b2,b3 = W[n][ks*16 + tq*2 + {0,1,8,9}].
    """
    n, k = v.shape
    x = v.reshape(n // 32, 4, 8, k // 32, 2, 2, 4, 2)  # NB nf g KB ks kh tq e
    x = x.permute(0, 3, 2, 6, 4, 1, 5, 7)  # NB KB g tq ks nf kh e  -> [NB, KB, lane, frag, b]
    x = x.reshape(n // 32, k // 32, 32, 8, 4)
    if bits == 16:
        return x.contiguous().view(torch.uint8).reshape(-1)
    if bits == 8:
        return x.contiguous().reshape(-1)
    assert bits == 4
    # word w holds frags (2w, 2w+1); nibble p = e*4 + fb*2 + kh
    x = x.reshape(n // 32, k // 32, 32, 4, 2, 2, 2)  # .. w fb kh e
    x = x.permute(0, 1, 2, 3, 6, 4, 5).reshape(-1, 2).to(torch.int32)  # .. w e fb kh -> nibble pairs
    return (x[:, 0] | (x[:, 1] << 4)).to(torch.uint8)


def pack_a4(q: torch.Tensor) -> torch.Tensor:
    """[N, K] uint4 codes -> m16n8k64 B fragments (src/gemm_a4.cu): 4 consecutive k per 16-bit unit, lowest k lowest."""
    g = q.reshape(q.shape[0], -1, 4).to(torch.int32)
    units = g[..., 0] | g[..., 1] << 4 | g[..., 2] << 8 | g[..., 3] << 12
    return pack_frags(units.to(torch.int16), 16)


def unpack_frags(buf: torch.Tensor, n: int, k: int, bits: int) -> torch.Tensor:
    """Inverse of pack_frags (self-check)."""
    if bits == 4:
        b = buf.to(torch.int32)
        x = torch.stack([b & 15, b >> 4], -1).reshape(n // 32, k // 32, 32, 4, 2, 2, 2)  # w e fb kh
        x = x.permute(0, 1, 2, 3, 5, 6, 4).reshape(n // 32, k // 32, 32, 8, 4).to(torch.uint8)
    elif bits == 8:
        x = buf.reshape(n // 32, k // 32, 32, 8, 4)
    else:
        x = buf.view(torch.float16).reshape(n // 32, k // 32, 32, 8, 4)
    x = x.reshape(n // 32, k // 32, 8, 4, 2, 4, 2, 2)  # NB KB g tq ks nf kh e
    return x.permute(0, 5, 2, 1, 4, 6, 3, 7).reshape(n, k)


# ---------------------------------------------------------------- reference math (mirrors modeling_flung.py)
def sinusoidal(t: torch.Tensor, dim: int = 256) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half) / half)
    args = t.float().unsqueeze(-1) * freqs
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def time_mlp(st: SafeTensors, prefix: str, t: torch.Tensor) -> torch.Tensor:
    w1, b1 = st.get(f"{prefix}.mlp.in_layer.weight"), st.get(f"{prefix}.mlp.in_layer.bias")
    w2, b2 = st.get(f"{prefix}.mlp.out_layer.weight"), st.get(f"{prefix}.mlp.out_layer.bias")
    return F.linear(F.silu(F.linear(sinusoidal(t), w1, b1)), w2, b2)


def schedule(steps: int):
    """Per step: (t, s, t_next, a, std) exactly as sample_block / sde_backtrack compute them."""
    ts = torch.linspace(1.0, T_MIN, steps + 1)  # float32, same kernel formula as CUDA
    rows = []
    for i in range(steps):
        t, tn = float(ts[i]), float(ts[i + 1])
        a = min(1.0, max(0.0, 1.0 - SDE_GAMMA * max(0.0, t - tn)))
        s = 1.0 - a * (1.0 - t)
        std = math.sqrt(max(0.0, s * s - (a * t) ** 2))
        rows.append((t, s, tn, a, std))
    return rows


def time_conditions(st: SafeTensors) -> dict[str, torch.Tensor]:
    """c [R, 3584] fp32: one row per (steps, i) with sigma = s (as fp32) and t_ref = t_next, plus clean (t=0)."""
    out = {}
    for steps in STEPS_SETS:
        sch = schedule(steps)
        s = torch.tensor([r[1] for r in sch], dtype=torch.float32)
        tn = torch.tensor([r[2] for r in sch], dtype=torch.float32)
        out[f"s{steps}"] = time_mlp(st, "time_embed", s) + time_mlp(st, "ref_time_embed", tn)
    out["clean"] = time_mlp(st, "time_embed", torch.zeros(1))
    return out


def modulation_rows(st: SafeTensors, layer: int, c: torch.Tensor) -> torch.Tensor:
    """[R, 6, 3584]: shift1, scale1, gate1, shift2, scale2, gate2."""
    sc = F.silu(c)
    m1 = F.linear(sc, st.get(f"blocks.{layer}.mod1.lin.weight"))
    m2 = F.linear(sc, st.get(f"blocks.{layer}.mod2.lin.weight"))
    return torch.cat([m1, m2], -1).view(c.shape[0], 6, -1)


# ---------------------------------------------------------------- layout
def load_config(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "config.json")) as f:
        c = json.load(f)
    return {k: c[k] for k in ("d_model", "depth", "n_heads", "vocab_size", "embed_scale", "rope_theta", "time_embed_dim")}


LINEAR_DEFAULT_BITS = [
    (r"blocks\.\d+\.(attn\.qkv|attn\.proj|mlp\.0|mlp\.2)$", 4),
    (r"output_head\.proj$", 8),
    (r"self_cond_proj$", 8),
]


def linear_bits(name: str, recipe: dict) -> int:
    """Per-linear bits: recipe (exact name or regex -> 4|8|16) overrides the defaults. Hook for the recipe."""
    for pat, bits in list(recipe.items()) + LINEAR_DEFAULT_BITS:
        if re.fullmatch(pat, name):
            assert bits in (4, 8, 16), (name, bits)
            return bits
    raise KeyError(name)


TRUNK_RE = r"blocks\.(\d+)\.(attn\.qkv|attn\.proj|mlp\.0|mlp\.2)"
# SoloQ: int4 activations for the two largest linears; int8 for the others and in the last layer, which alone caused most of the loss of int4
SOLOQ_A4 = r"blocks\.(\d|[12]\d|3[0-2])\.(attn\.qkv|mlp\.0)"


def orbit_lut() -> list[int]:
    """abits 8: the paper's 4-bit Lloyd-Max codebook for N(0, 1), scaled so the outer level is 127 and rounded to int8."""
    c = O.lloyd_max(4)
    return [int(round(float(v) * 127 / float(c[-1]))) for v in c]


def orbit_meta(name: str, k: int, abits: int, astep: str, wgrid: str, twice: bool = False, wmse: bool = False) -> dict:
    """Rotation of a trunk linear's input: Pi_k of tools/orbit.py. mlp.2's permutation is folded into mlp.0's rows.
    step: 0 = absmax per token; else the paper's fixed grid, sx = rms * step. twice (not in the paper): a second RPBH round
    (own permutation and signs, rpbh(k, 1)) after the first, so an outlier channel spreads over all k coordinates, not one block."""
    perm = "" if name.endswith("mlp.2") else f"orbit.perm.{k}"
    norm = astep == "norm" or (astep == "auto" and abits == 4)
    m = {"perm": perm, "sign": f"orbit.sign.{k}", "hlog": O.block_size(k).bit_length() - 1,
         "step": O.uniform_step(abits) if norm else 0.0}
    if wmse:
        m["wmse"] = True
    if twice:
        m |= {"perm2": f"orbit.perm2.{k}", "sign2": f"orbit.sign2.{k}"}
    if abits == 8:
        m["lut"] = orbit_lut() if wgrid == "lloyd" else [2 * u - 15 for u in range(16)]
    return m


def plan_tensors(cfg: dict, st: SafeTensors, recipe: dict, svdq: "Svdq", orbit: dict | None = None, soloq: bool = False, soloq_w8: int = 0,
                 embed_int8: bool = False):
    """Ordered list of (name, dtype, shape, nbytes) plus linear metadata."""
    d, L, V = cfg["d_model"], cfg["depth"], cfg["vocab_size"]
    tensors, linears = [], {}

    def add(name, dtype, shape):
        size = {"u8": 1, "f16": 2, "f32": 4, "f64": 8, "i32": 4}[dtype] * int(np.prod(shape))
        tensors.append((name, dtype, list(shape), size))

    def add_linear(name, n, k):
        bits = linear_bits(name, recipe)
        assert n % 128 == 0 and k % GROUP == 0, (name, n, k)
        if soloq and (m := re.fullmatch(TRUNK_RE + r"|output_head\.proj", name)):
            bits = 8 if soloq_w8 and int(m[1] or L) >= L - soloq_w8 else 4
            linears[name] = {"bits": bits, "abits": 4 if bits == 4 and re.fullmatch(SOLOQ_A4, name) else 8, "N": n, "K": k, "group": 0,
                             "soloq": {"sign": f"orbit.sign.{k}", "hlog": O.block_size(k).bit_length() - 1}}
            if name.endswith("attn.proj"):  # its input channels differ by head: each Hadamard block gets some of every head
                linears[name]["soloq"]["stride"] = True
            add(f"{name}.qweight", "u8", [n * k * bits // 8])
            add(f"{name}.sw", "f32", [n])
            if name.endswith(("attn.qkv", "mlp.0")):  # the modulation in front of them also centres and scales their input: W E[x] is added here
                linears[name]["soloq"]["off"] = True
                add(f"{name}.off", "f32", [n])
            return
        if orbit and re.fullmatch(TRUNK_RE, name):
            op = re.fullmatch(TRUNK_RE, name).group(2)
            linears[name] = {"bits": 4, "abits": orbit["abits"][op], "N": n, "K": k, "group": 0,
                             "orbit": orbit_meta(name, k, orbit["abits"][op], orbit["astep"], orbit["wgrid"], op in orbit["twice"],
                                                orbit["wmse"])}
            add(f"{name}.qweight", "u8", [n * k // 2])
            add(f"{name}.wc", "f32", [n, 2])
            return
        if svdq.has(name):
            abits, r = svdq.shape(name)
            g = 64 if abits == 4 else GROUP
            linears[name] = {"bits": 4, "abits": abits, "N": n, "K": k, "group": g, "rank": r}
            add(f"{name}.qweight", "u8", [n * k // 2])
            add(f"{name}.scale", "f16", [k // g, n])
            add(f"{name}.min", "f16", [k // g, n])
            if abits == 4:
                add(f"{name}.inv_smooth", "f32", [k])
            if r:
                add(f"{name}.down", "u8", [-(-r // 128) * 128 * k * 2])
                add(f"{name}.up", "u8", [n * r * 2])
            return
        linears[name] = {"bits": bits, "N": n, "K": k, "group": GROUP}
        add(f"{name}.qweight", "u8", [n * k * bits // 8])
        if bits < 16:
            add(f"{name}.scale", "f16", [k // GROUP, n])
            add(f"{name}.min", "f16", [k // GROUP, n])

    add("embed", "u8" if embed_int8 else "f16", [V, d])
    if embed_int8:
        add("embed.scale", "f32", [V])
    add_linear("self_cond_proj", d, 2 * d)
    add("self_cond_proj.bias", "f32", [d])
    for i in range(L):
        add(f"blocks.{i}.q_norm", "f32", [64])
        add(f"blocks.{i}.k_norm", "f32", [64])
        for lin, (n, k) in {"attn.qkv": (3 * d, d), "attn.proj": (d, d), "mlp.0": (2 * 9600, d), "mlp.2": (d, 9600)}.items():
            assert list(st.header[f"blocks.{i}.{lin}.weight"]["shape"]) == [n, k]
            add_linear(f"blocks.{i}.{lin}", n, k)
    add_linear("output_head.proj", V, d)
    add("output_head.bias", "f32", [V])
    if orbit or soloq:
        for k in (d, 9600):
            if k == d and orbit:
                add(f"orbit.perm.{k}", "i32", [k])
            add(f"orbit.sign.{k}", "f32", [k])
            if any(m.get("orbit", {}).get("perm2") == f"orbit.perm2.{k}" for m in linears.values()):
                add(f"orbit.perm2.{k}", "i32", [k])
                add(f"orbit.sign2.{k}", "f32", [k])
    for steps in STEPS_SETS:
        add(f"mod.s{steps}", "f16", [steps, L, 6, d])
        add(f"sched.s{steps}", "f64", [steps, 5])
    add("mod.clean", "f16", [1, L, 6, d])
    return tensors, linears


# ---------------------------------------------------------------- conversion
class Writer:
    def __init__(self, path, header: dict, tensors):
        offset = 0
        index = {}
        for name, dtype, shape, nbytes in tensors:
            index[name] = {"dtype": dtype, "shape": shape, "offset": offset, "nbytes": nbytes}
            offset += -(-nbytes // ALIGN) * ALIGN
        header = {**header, "tensors": index}
        blob = json.dumps(header).encode()
        self.data_start = -(-(16 + len(blob)) // 4096) * 4096
        self.index = index
        self.f = open(path, "wb")
        self.f.write(MAGIC + struct.pack("<II", VERSION, len(blob)) + blob)
        self.f.truncate(self.data_start + offset)
        self.done = set()

    def put(self, name: str, t: torch.Tensor):
        e = self.index[name]
        dt = {"u8": torch.uint8, "f16": torch.float16, "f32": torch.float32, "f64": torch.float64, "i32": torch.int32}[e["dtype"]]
        assert t.dtype == dt, (name, t.dtype, dt)
        b = t.contiguous().view(torch.uint8).numpy().tobytes() if t.numel() else b""
        assert len(b) == e["nbytes"], (name, len(b), e["nbytes"])
        self.f.seek(self.data_start + e["offset"])
        self.f.write(b)
        self.done.add(name)

    def close(self):
        missing = set(self.index) - self.done
        self.f.close()
        if missing:
            raise RuntimeError(f"tensors not written: {sorted(missing)[:5]} ...")


class Gptq:
    """the GPTQ codes (golden/quant/gptq/L{ii}.safetensors): w = (q - zero) * scale, g128 along K.
    Mapped to the engine form w = q * s + m with s = scale, m = -zero * scale (fp16)."""

    def __init__(self, path: str | None):
        self.path = path
        self._layer: int | None = None
        self._data: dict[str, torch.Tensor] | None = None

    def get(self, name: str):
        m = re.fullmatch(r"blocks\.(\d+)\.(attn\.qkv|attn\.proj|mlp\.0|mlp\.2)", name)
        if not self.path or not m:
            return None
        from safetensors.torch import load_file

        layer = int(m.group(1))
        if self._layer != layer:
            self._data = load_file(os.path.join(self.path, f"L{layer:02d}.safetensors"))
            self._layer = layer
        t = self._data
        q, sc, z = (t[f"{m.group(2)}.weight.{k}"] for k in ("q", "scale", "zero"))
        s = sc.t().contiguous()
        return q.contiguous(), s, (-(z.float()) * s.float().t()).t().half().contiguous()


class Svdq:
    """4-bit + low-rank linears from ref/svdq_run.py (L{ii}.safetensors) for the ops in `ops`."""

    def __init__(self, path: str | None, ops: str):
        self.path, self.ops = path, ops.split(",")

    def _find(self, name: str):
        m = re.fullmatch(r"blocks\.(\d+)\.(.+)", name)
        if self.path and m and m.group(2) in self.ops:
            return os.path.join(self.path, f"L{int(m.group(1)):02d}.safetensors"), m.group(2)
        return None

    def has(self, name: str) -> bool:
        return self._find(name) is not None

    def get(self, name: str, key: str) -> torch.Tensor:
        from safetensors import safe_open

        path, op = self._find(name)
        with safe_open(path, framework="pt") as f:
            return f.get_tensor(f"{op}.{key}")

    def shape(self, name: str) -> tuple[int, int]:
        """(activation bits, rank); weight groups of 64 mean the W4A4 format, 128 the W4A8 one."""
        group = self.get(name, "q").shape[1] // self.get(name, "scale").shape[1]
        return {64: 4, GROUP: 8}[group], self.get(name, "down").shape[0]


def svdq_tensors(q, scale, zero, smooth, down, up) -> dict[str, torch.Tensor]:
    """Engine tensors of one ref/svdq.py linear; w = q * s + m with m = -zero * scale, as for GPTQ."""
    s, r, a4 = scale.float(), down.shape[0], scale.shape[1] * 64 == q.shape[1]
    assert r % 64 == 0, f"rank {r} must be a multiple of 64"
    out = {"qweight": pack_a4(q) if a4 else pack_frags(q, 4), "scale": s.t().half().contiguous(), "min": (-zero.float() * s).t().half().contiguous()}
    if a4:
        out["inv_smooth"] = 1.0 / smooth.float()
    if r:
        pad = torch.zeros(-r % 128, down.shape[1], dtype=torch.float16)
        out |= {"down": pack_frags(torch.cat([down.half(), pad]), 16), "up": pack_frags(up.half(), 16)}
    return out


MSE_MULTS = torch.linspace(0.7, 1.5, 33).tolist()


def orbit_quant(w: torch.Tensor, perm, sign, lut: list[int] | None = None, r2=None, mse: bool = False, bits: int = 4):
    """Rows of w [N, K] rotated (W Pi^T), one scale per row (src/gemm_orbit.cu). Returns u uint8 [N, K] 4-bit codes,
    wc f32 [N, 2], relerr.  lut None (int4 GEMM): midrise codes j = floor(w' / sw) in [-8, 8), u = j + 8, sw = rms * step,
    wc = {sw, 1/2 sum u - 15/4 K}.  lut (int8 GEMM): u = nearest codebook entry lut[u] * sw, sw = rms * c_max / 127 for the
    Lloyd-Max codebook (= 1/2 rms * step for the uniform one), wc = {sw, 0}. r2: (perm, sign) of a second RPBH round.
    mse: per row, sw times the multiplier in MSE_MULTS with the least squared error on the row itself (data-free).
    bits 8: midrise codes in [-128, 128), u = j + 128, sw = absmax / 127.5."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    k = w.shape[1]
    if lut is not None:
        lv = torch.tensor(lut, dtype=torch.float32, device=dev)
        unit = float(O.lloyd_max(4)[-1]) / 127 if lut[0] != -15 else O.uniform_step(4) / 2
        cuts = (lv[1:] + lv[:-1]) / 2
    us, wcs, err, ref = [], [], 0.0, 0.0
    for i in range(0, w.shape[0], 2048):
        wr = O.rotate(w[i:i + 2048].to(dev), perm, sign)
        if r2 is not None:
            wr = O.rotate(wr, *r2)
        rms = wr.norm(dim=1) / math.sqrt(k)

        def q(sw):  # codes u and dequantized rows for row scales sw
            if lut is None:
                h = 1 << bits - 1
                j = torch.floor(wr / sw.clamp(min=1e-30)[:, None]).clamp(-h, h - 1)
                return (j + h).to(torch.uint8), (j + 0.5) * sw[:, None]
            u = torch.bucketize(wr / sw.clamp(min=1e-30)[:, None], cuts).to(torch.uint8)
            return u, lv[u.long()] * sw[:, None]

        sw = wr.abs().amax(1) / 127.5 if bits == 8 else rms * (O.uniform_step(4) if lut is None else unit)
        if mse:
            best, berr = sw, (q(sw)[1] - wr).pow(2).sum(1)
            for m in MSE_MULTS:
                e = (q(sw * m)[1] - wr).pow(2).sum(1)
                best, berr = torch.where(e < berr, sw * m, best), torch.minimum(e, berr)
            sw = best
        u, deq = q(sw)
        cw = 0.5 * u.sum(1, dtype=torch.float64).float() - 3.75 * k if lut is None else torch.zeros_like(sw)
        err += float((deq - wr).pow(2).sum())
        ref += float(wr.pow(2).sum())
        us.append(u.cpu())
        wcs.append(torch.stack([sw, cw], 1).cpu())
    return torch.cat(us), torch.cat(wcs), math.sqrt(err / ref)


def pair_rows(t: torch.Tensor) -> torch.Tensor:
    """mlp.0 rows [gate | up] -> per 32 rows: 16 gate rows, then the 16 up rows of the same hidden units (gemm_orbit.cu GLU)."""
    h = t.shape[0] // 2
    return torch.stack([t[:h].reshape(h // 16, 16, *t.shape[1:]), t[h:].reshape(h // 16, 16, *t.shape[1:])], 1).reshape(t.shape)


def convert_linear(w: Writer, st: SafeTensors, name: str, meta: dict, src: str, gptq: Gptq, svdq: Svdq, soloq: str | None = None):
    bits = meta["bits"]
    if "soloq" in meta:  # codes, row scales and offsets of ref/soloq_run.py; plain rounding to 8 bits and for a linear that it has not fitted
        fit, err, off = os.path.join(soloq, name), float("nan"), [torch.zeros(meta["N"])] if "off" in meta["soloq"] else []
        if fitted := os.path.exists(f"{fit}.pt"):
            u, sw, *off = torch.load(f"{fit}.pt")
        if bits == 8 or not fitted:
            wt = st.get(src)
            if os.path.exists(f"{fit}.in.pt"):  # the modulation divides the input by this
                wt *= torch.load(f"{fit}.in.pt")[1]
            u, wc, err = orbit_quant(wt, O.stride_perm(meta["K"]) if "stride" in meta["soloq"] else None, O.rpbh(meta["K"])[1], bits=bits)
            sw = wc[:, 0]
        if name.endswith("mlp.0"):
            u, sw, *off = map(pair_rows, (u, sw, *off))
        w.put(f"{name}.qweight", pack_a4(u) if bits == 4 else torch.stack([pack_a4(d).view(-1, 2048) for d in (u >> 4, u & 15)], 1).reshape(-1))
        w.put(f"{name}.sw", sw)
        for t in off:
            w.put(f"{name}.off", t)
        return err
    if "orbit" in meta:
        wt = st.get(src)
        perm, sign = O.rpbh(meta["K"])
        if name.endswith("mlp.0"):  # mlp.2's input permutation, then the GLU pairing
            p9 = O.rpbh(wt.shape[0] // 2)[0]
            wt = pair_rows(torch.cat([wt[: wt.shape[0] // 2][p9], wt[wt.shape[0] // 2:][p9]]))
        u, wc, err = orbit_quant(wt, perm, sign, meta["orbit"].get("lut"), O.rpbh(meta["K"], 1) if "perm2" in meta["orbit"] else None,
                                 meta["orbit"].get("wmse", False))
        w.put(f"{name}.qweight", pack_a4(u))
        w.put(f"{name}.wc", wc)
        return err
    if "abits" in meta:
        for k, t in svdq_tensors(*(svdq.get(name, k) for k in ("q", "scale", "zero", "smooth", "down", "up"))).items():
            w.put(f"{name}.{k}", t)
        return float("nan")  # fitted to the output, not to the weight: see the svdq run's report.jsonl
    wt = st.get(src)
    if bits == 16:
        w.put(f"{name}.qweight", pack_frags(wt.half(), 16))
        return 0.0
    pre = gptq.get(name) if bits == 4 else None
    q, s, m = pre if pre is not None else quantize_rtn(wt, bits)
    w.put(f"{name}.qweight", pack_frags(q, bits))
    w.put(f"{name}.scale", s)
    w.put(f"{name}.min", m)
    err = dequant(q, s, m) - wt
    return float(err.norm() / wt.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--recipe", help="json {linear name or regex: bits}")
    ap.add_argument("--gptq", help="dir with the GPTQ codes L{ii}.safetensors (used for 4-bit trunk linears)")
    ap.add_argument("--svdq", help="dir with the 4-bit + low-rank linears of ref/svdq_run.py")
    ap.add_argument("--svdq-ops", default="attn.qkv,attn.proj,mlp.0,mlp.2", help="which trunk linears use --svdq")
    ap.add_argument("--orbit", help="trunk linears as OrbitQuant (rotated, per-row / per-token scales): activation bits, "
                    "one number or per linear, e.g. attn.qkv:4,attn.proj:8,mlp.0:4,mlp.2:8")
    ap.add_argument("--orbit-astep", default="auto", choices=["auto", "absmax", "norm"],
                    help="token scale: absmax, or the paper's fixed grid (rms * step); auto: the grid for int4, absmax for int8")
    ap.add_argument("--orbit-wmse", action="store_true", help="per-row weight scale by least squared error on the row (data-free)")
    ap.add_argument("--orbit-twice", default="", help="linears with a second RPBH round, e.g. mlp.2 or attn.qkv,attn.proj,mlp.0,mlp.2")
    ap.add_argument("--orbit-wgrid", default="lloyd", choices=["lloyd", "uniform"], help="weight codebook of 8-bit-activation linears")
    ap.add_argument("--soloq", help="trunk linears and output head in SoloQ form (gemm_soloq.cu), codes from this dir of ref/soloq_run.py; "
                    "plain rounding for a linear that is not in it")
    ap.add_argument("--soloq-w8", type=int, default=0, metavar="N", help="with --soloq: 8-bit weights in the output head and the last N blocks")
    ap.add_argument("--embed-int8", action="store_true", help="embedding table in int8 with one scale per row instead of fp16")
    ap.add_argument("--layers", type=int, default=None, help="debug: only convert this many blocks")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("CONVERT_THREADS", os.cpu_count() or 8)))

    st = SafeTensors(os.path.join(args.model_dir, "model.safetensors"))
    cfg = load_config(args.model_dir)
    if args.layers:
        cfg["depth"] = args.layers
    recipe = json.load(open(args.recipe)) if args.recipe else {}
    gptq, svdq = Gptq(args.gptq), Svdq(args.svdq, args.svdq_ops)
    orbit = None
    if args.orbit:
        ops = ("attn.qkv", "attn.proj", "mlp.0", "mlp.2")
        ab = dict.fromkeys(ops, int(args.orbit)) if args.orbit.isdigit() else {k: int(v) for k, v in (x.split(":") for x in args.orbit.split(","))}
        assert set(ab) == set(ops) and set(ab.values()) <= {4, 8}, args.orbit
        twice = set(filter(None, args.orbit_twice.split(",")))
        assert twice <= set(ops), args.orbit_twice
        orbit = {"abits": ab, "astep": args.orbit_astep, "wgrid": args.orbit_wgrid, "twice": twice, "wmse": args.orbit_wmse}
    tensors, linears = plan_tensors(cfg, st, recipe, svdq, orbit, bool(args.soloq), args.soloq_w8, args.embed_int8)
    w = Writer(args.out, {"config": cfg, "linears": linears, "group": GROUP, "steps_sets": list(STEPS_SETS)}, tensors)
    L, d = cfg["depth"], cfg["d_model"]

    e = F.normalize(st.get("embed_table.weight"), dim=-1) * cfg["embed_scale"]
    if args.embed_int8:
        s = e.abs().amax(1) / 127
        w.put("embed", torch.round(e / s.clamp(min=1e-30)[:, None]).to(torch.int8).view(torch.uint8))
        w.put("embed.scale", s)
    else:
        w.put("embed", e.half())
    del e
    print("self_cond_proj relerr", convert_linear(w, st, "self_cond_proj", linears["self_cond_proj"], "self_cond_proj.weight", gptq, svdq), flush=True)
    w.put("self_cond_proj.bias", st.get("self_cond_proj.bias"))

    conds = time_conditions(st)
    mods = {k: torch.empty(c.shape[0], L, 6, d, dtype=torch.float16) for k, c in conds.items()}
    for i in range(L):
        w.put(f"blocks.{i}.q_norm", st.get(f"blocks.{i}.attn.norm.query_norm.scale"))
        w.put(f"blocks.{i}.k_norm", st.get(f"blocks.{i}.attn.norm.key_norm.scale"))
        errs = []
        for lin in ("attn.qkv", "attn.proj", "mlp.0", "mlp.2"):
            name = f"blocks.{i}.{lin}"
            errs.append(convert_linear(w, st, name, linears[name], f"{name}.weight", gptq, svdq, args.soloq))
        for k, c in conds.items():
            rows = modulation_rows(st, i, c)
            for op, j in (("attn.qkv", 0), ("mlp.0", 3)):  # (1 + scale) LN(h) + shift becomes ((1 + scale) LN(h) + shift - mu) / s
                if args.soloq and os.path.exists(f := os.path.join(args.soloq, f"blocks.{i}.{op}.in.pt")):
                    mu, s = torch.load(f)
                    rows[:, j], rows[:, j + 1] = (rows[:, j] - mu) / s, (1 + rows[:, j + 1]) / s - 1
            assert rows.abs().max() < 6e4, "modulation exceeds fp16 range"
            mods[k][:, i] = rows.half()
        print(f"block {i} relerr " + " ".join(f"{x:.4f}" for x in errs), flush=True)
    for steps in STEPS_SETS:
        w.put(f"mod.s{steps}", mods[f"s{steps}"])
        w.put(f"sched.s{steps}", torch.tensor(schedule(steps), dtype=torch.float64))
    w.put("mod.clean", mods["clean"])
    print("head relerr", convert_linear(w, st, "output_head.proj", linears["output_head.proj"], "output_head.proj.weight", gptq, svdq, args.soloq), flush=True)
    w.put("output_head.bias", st.get("output_head.proj.bias"))
    if orbit or args.soloq:
        for k in (d, 9600):
            perm, sign = O.rpbh(k)
            if k == d and orbit:
                w.put(f"orbit.perm.{k}", perm.to(torch.int32))
            w.put(f"orbit.sign.{k}", sign.float())
            if any(n == f"orbit.perm2.{k}" for n, *_ in tensors):
                p2, s2 = O.rpbh(k, 1)
                w.put(f"orbit.perm2.{k}", p2.to(torch.int32))
                w.put(f"orbit.sign2.{k}", s2.float())
    w.close()
    print("wrote", args.out, os.path.getsize(args.out) / 1e9, "GB")


if __name__ == "__main__":
    sys.exit(main())
