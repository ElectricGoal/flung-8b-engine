"""Weights for tools/convert.py --soloq: linears rotated by signs and block Hadamard transforms, one scale per weight row and per token,
4-bit codes fitted to the layer's output on replies the engine generates itself.

  python ref/soloq_run.py collect  --model models/flung-8b --engine out/flung8b_orbit.eng --data out/soloq_calib.pt
  python ref/soloq_run.py quantize --model models/flung-8b --data out/soloq_calib.pt --out out/soloq       # ~5 GB of VRAM

collect answers SELF_PROMPTS (ref/prompts.py, written for this; no dataset) with build/flung_engine and keeps a few denoise steps of
every block. quantize pushes those passes through the model one layer at a time, reading the bf16 weights of that layer only; the
output of each quantized linear is what the next one is fitted on. A linear is y = W x = (W H D)(D H x): the rotated weights are rounded to
the 4-bit midrise grid with GPTQ against the quantized rotated inputs, then one least-squares scale per row. SoloQ (arXiv 2610.07121), whose
frame this is (rotation, uniform grid, scale-only bias correction), rounds each weight on its own, without data.
Activations are int8, or int4 where convert.SOLOQ_A4 says so. The modulation in front of attn.qkv and mlp.0 also centres and scales their
input per channel.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import convert as cv  # noqa: E402
import orbit as O  # noqa: E402
from prompts import SELF_PROMPTS  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OPS = ("attn.qkv", "attn.proj", "mlp.0", "mlp.2")
HEAD = "output_head.proj"
D, NH, HD, FF = 3584, 56, 64, 9600
CLEAN = 0.3  # share of the clean passes (prompt, commits) in the fit; they are fewer tokens, but every later step reads their K and V


# ---------------------------------------------------------------- calibration passes
def collect(a):
    from importlib.machinery import SourceFileLoader
    from tokenizers import Tokenizer

    cli = SourceFileLoader("flung_cli", os.path.join(ROOT, "tools", "flung")).load_module()
    tok = Tokenizer.from_file(os.path.join(cli.MODEL, "tokenizer.json"))
    fifo = a.data + ".fifo"
    os.mkfifo(fifo)
    p = subprocess.Popen([os.path.join(ROOT, "build", "flung_engine"), a.engine, "--seed", "7", "--max-new", "256", "--ctx", "1024", "--end-id",
                          str(tok.token_to_id("<|im_end|>")), "--step-dump", fifo], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    rng, docs = random.Random(0), []
    for m in SELF_PROMPTS:
        ids, blocks = tok.encode(cli.render([{"role": "user", "content": m}]), add_special_tokens=False).ids, {}
        p.stdin.write(" ".join(map(str, ids)) + "\n")
        p.stdin.flush()
        with open(fifo, "rb") as f:  # per step: block, step, n, x_in [n, D], argmax [n], x0 [n, D]; x0 is the next step's hint
            while h := f.read(12):
                b, s, n = struct.unpack("<3i", h)
                read = lambda k, t: torch.from_numpy(np.frombuffer(f.read(4 * k), t).copy())
                x, _, x0 = read(n * D, np.float32), read(n, np.int32), read(n * D, np.float32)
                blocks.setdefault(b, []).append((s, x.half().view(n, D), hint if s else torch.zeros(n, D).half()))
                hint = x0.half().view(n, D)
        edges = {b: np.linspace(0, len(r), min(a.steps, len(r)) + 1).astype(int) for b, r in blocks.items()}
        docs.append({"prompt": ids, "ids": json.loads(p.stdout.readline())["ids"],
                     "blocks": [[blocks[b][rng.randrange(i, j)] for i, j in zip(e[:-1], e[1:])] for b, e in sorted(edges.items())]})
    p.stdin.close()
    if p.wait():
        raise RuntimeError("the engine failed")
    os.remove(fifo)
    torch.save(docs, a.data)
    print(f"{len(docs)} replies, {sum(len(b) for d in docs for b in d['blocks'])} denoise steps kept, {os.path.getsize(a.data) / 1e9:.2f} GB")


class Passes:
    """Every pass of the replies in cache order: prefill chunks, the kept denoise steps of a block, its commit. h: the trunk's input."""

    def __init__(self, st: cv.SafeTensors, docs: list[dict], embed_scale: float):
        e = st.header["embed_table.weight"]  # only the rows in use: the table is 2.2 GB in fp32
        table = np.memmap(st.path, np.uint16, "r", st.base + e["data_offsets"][0], tuple(e["shape"]))
        E = lambda ids: F.normalize(torch.from_numpy(table[ids].astype(np.int32) << 16).view(torch.float32), dim=-1) * embed_scale
        W, b = st.get("self_cond_proj.weight"), st.get("self_cond_proj.bias")
        self.list, hs, pos, mod, n0 = [], [], [], [], 0

        def add(x, hint, start, row, past):
            nonlocal n0
            n = len(x)
            self.list.append({"rows": slice(n0, n0 + n), "past": list(past), "clean": row == 0})
            hs.append(torch.cat([x.float(), hint.float()], 1) @ W.T + b)
            pos.append(torch.arange(start, start + n))
            mod.append(torch.full((n,), row))
            n0 += n
            return len(self.list) - 1

        for d in docs:
            ids, pad, chain, a = d["prompt"], -len(d["prompt"]) % 128, [], 0
            while a < len(ids):
                e = min(len(ids), a + 128 - (pad + a) % 128)
                chain.append(add(E(ids[a:e]), E(ids[a:e]), pad + a, 0, chain))
                a = e
            for i, steps in enumerate(d["blocks"]):
                for s, x, hint in steps:
                    add(x, hint, pad + a, 1 + s, chain)
                if i + 1 < len(d["blocks"]):
                    c = d["ids"][128 * i:128 * i + len(steps[0][1])]
                    chain.append(add(E(c), E(c), pad + a, 0, chain))
                    a += len(c)
        self.h, self.pos, self.mod = torch.cat(hs).to(DEV), torch.cat(pos).to(DEV), torch.cat(mod).to(DEV)


# ---------------------------------------------------------------- one linear
STEP = O.uniform_step(4)
STEP_A4, BC = 0.34, 1.0117  # gemm_soloq.cu


def gptq(W: torch.Tensor, H: torch.Tensor, U: torch.Tensor, block: int = 128):
    """W [N, K] on the grid (u - 15/2) sw, one sw per row: OBS column updates in natural order, then one pass of coordinate descent on the
    codes, both against the damped Hessian H (U: upper Cholesky factor of its inverse). Returns u uint8 and sw (least squares in H)."""
    N, K = W.shape
    near = lambda v: torch.floor(v).clamp(-8, 7) + 0.5
    sw, V, C = W.norm(dim=1) * (STEP / math.sqrt(K)), W.clone(), torch.empty_like(W)
    for a in range(0, K, block):
        b = min(a + block, K)
        V1, E, U1 = V[:, a:b].clone(), torch.empty(N, b - a, device=W.device), U[a:b, a:b]
        for i in range(b - a):
            C[:, a + i] = c = near(V1[:, i] / sw)
            E[:, i] = e = (V1[:, i] - c * sw) / U1[i, i]
            V1[:, i:] -= e[:, None] * U1[i, i:]
        V[:, b:] -= E @ U[a:b, b:]
    del V
    scale = lambda: (lambda CH: (W * CH).sum(1) / (C * CH).sum(1))(C @ H)
    sw = scale()
    for a in range(0, K, block):
        b = min(a + block, K)
        G, H1 = (C * sw[:, None] - W) @ H[:, a:b], H[a:b, a:b]
        for i in range(b - a):
            c = near(C[:, a + i] - G[:, i] / (sw * H1[i, i]))
            G += ((c - C[:, a + i]) * sw)[:, None] * H1[i]
            C[:, a + i] = c
    return (C + 7.5).to(torch.uint8), scale()


class Linear:
    """y = W x with both sides quantized as gemm_soloq.cu computes it. x [T, K]: fitting tokens with weights w. stride: channel order of the
    rotation. fold: z = (x - mu) / s with s = (E (x - mu)_k^2 / |W_k|^2)^(1/4), of all diagonals the one with the least noise. a4: int4 activations."""

    def __init__(self, W: torch.Tensor, x: torch.Tensor, w: torch.Tensor, damp: float, stride: bool = False, fold: bool = False, a4: bool = False):
        K = W.shape[1]
        self.h, self.sign, self.perm = O.block_size(K), O.rpbh(K)[1].to(DEV), (O.stride_perm(K) if stride else torch.arange(K)).to(DEV)
        self.fold, self.a4, self.mu, self.s, self.off = fold, a4, 0.0, 1.0, 0.0
        parts = torch.arange(len(x), device=DEV).split(4096)
        if fold:
            W = W.to(DEV)
            self.mu = sum(w[t] @ x[t].float() for t in parts) / w.sum()
            e2 = sum(w[t] @ (x[t].float() - self.mu).pow(2) for t in parts)
            s = ((e2 + 1e-3 * e2.mean()) / W.pow(2).sum(0).clamp(min=1e-12)).pow(0.25)
            self.s, self.off = s / s.log().mean().exp(), W @ self.mu
        H = torch.zeros(K, K, device=DEV)
        for t in parts:
            z = self.act(x[t])
            H += z.T @ (z * w[t, None])
        H.diagonal().add_(damp * float(H.diagonal().mean()))
        U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
        self.u, self.sw = (torch.cat(t) for t in zip(*(gptq(self.rotate(r.to(DEV) * self.s), H, U) for r in W.split(19200))))

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        return O.fwht((x[:, self.perm] * self.sign).view(len(x), -1, self.h)).view(x.shape)

    def act(self, x: torch.Tensor) -> torch.Tensor:
        z = self.rotate((x.float() - self.mu) / self.s)
        if self.a4:  # shortcut: the clean passes get int4 noise too, the engine runs them with int8; quantize per pass if the fit is redone
            s = z.pow(2).mean(1, keepdim=True).sqrt().clamp(min=1e-30) * STEP_A4
            return torch.round(z / s).clamp(-8, 7) * s * BC
        s = z.abs().amax(1, keepdim=True).clamp(min=1e-30) / 127
        return torch.round(z / s) * s

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        z = self.act(x)
        return torch.cat([z @ (u.float() - 7.5).T for u in self.u.split(4096)], 1) * self.sw + self.off


# ---------------------------------------------------------------- trunk
def rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    a = pos.double()[:, None] / 10000 ** (torch.arange(0, HD, 2, device=DEV, dtype=torch.float64) / HD)
    c, s = a.cos().float()[:, None], a.sin().float()[:, None]
    return torch.stack([c * x[..., 0::2] - s * x[..., 1::2], s * x[..., 0::2] + c * x[..., 1::2]], -1).flatten(-2)


@torch.no_grad()
def quantize(a):
    st, cfg = cv.SafeTensors(os.path.join(a.model, "model.safetensors")), cv.load_config(a.model)
    P = Passes(st, torch.load(a.data), cfg["embed_scale"])
    conds = cv.time_conditions(st)
    cond = torch.cat([conds["clean"], conds["s64"]])
    h, clean = P.h, P.mod == 0
    cw = torch.where(clean, CLEAN / clean.sum(), (1 - CLEAN) / (~clean).sum())
    chunks = torch.arange(len(h), device=DEV).split(2048)
    norm2 = lambda x: torch.cat([r.float().pow(2).sum(1) for r in x.split(2048)]).clamp(min=1e-12)

    def save(name, q):
        torch.save((q.u.cpu(), q.sw.cpu(), *((q.off.cpu(),) if q.fold else ())), os.path.join(a.out, f"{name}.pt"))
        if q.fold:
            torch.save((q.mu.cpu(), q.s.cpu()), os.path.join(a.out, f"{name}.in.pt"))

    os.makedirs(a.out, exist_ok=True)
    for i in range(cfg["depth"]):
        t0, get, err = time.time(), lambda n: st.get(f"blocks.{i}.{n}").to(DEV), []
        M = cv.modulation_rows(st, i, cond).to(DEV)
        ln = lambda k: torch.cat([(1 + M[P.mod[t], k + 1]) * F.layer_norm(h[t], (D,), eps=1e-6) + M[P.mod[t], k] for t in chunks])
        norm = lambda x, n: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * get(f"attn.norm.{n}_norm.scale")

        def fit(op, x, use):  # quantizes the linear on x, then hands its output on chunk by chunk
            W = get(f"{op}.weight")
            q = Linear(W, x, cw / norm2(x), a.damp, op == "attn.proj", op in ("attn.qkv", "mlp.0"), bool(re.fullmatch(cv.SOLOQ_A4, f"blocks.{i}.{op}")))
            e = 0.0
            for t in chunks:
                y, ref = q(x[t]), x[t].float() @ W.T
                e += float(((y - ref).pow(2).sum(1) / ref.pow(2).sum(1).clamp(min=1e-12)).sum()) / len(h)
                use(y, t)
            err.append(math.sqrt(e))
            save(f"blocks.{i}.{op}", q)

        def add(k):
            return lambda y, t: h.index_add_(0, t, M[P.mod[t], k] * y)

        q, k, v = (torch.empty(len(h), NH, HD, device=DEV, dtype=torch.float16) for _ in range(3))

        def split(y, t):
            yq, yk, yv = y.view(-1, 3, NH, HD).unbind(1)
            q[t], k[t], v[t] = rope(norm(yq, "query"), P.pos[t]).half(), rope(norm(yk, "key"), P.pos[t]).half(), yv.half()

        fit("attn.qkv", ln(0), split)
        o = torch.empty(len(h), D, device=DEV)
        for p in P.list:
            kk, vv = (torch.cat([z[P.list[j]["rows"]] for j in p["past"]] + [z[p["rows"]]]).float().transpose(0, 1) for z in (k, v))
            o[p["rows"]] = F.scaled_dot_product_attention(q[p["rows"]].float().transpose(0, 1), kk, vv).transpose(0, 1).reshape(-1, D)
        del q, k, v
        fit("attn.proj", o, add(2))
        del o
        u = torch.empty(len(h), FF, device=DEV, dtype=torch.bfloat16)
        fit("mlp.0", ln(3), lambda y, t: u.index_copy_(0, t, (F.silu(y[:, :FF]) * y[:, FF:]).bfloat16()))
        fit("mlp.2", u, add(5))
        del u
        print(f"block {i} output error " + " ".join(f"{op} {e:.4f}" for op, e in zip(OPS, err)) + f"  {time.time() - t0:.0f} s", flush=True)
    t = (~clean).nonzero()[:, 0]  # only denoise passes use the head
    x = F.layer_norm(F.layer_norm(h[t], (D,), eps=1e-6), (D,), eps=1e-6)
    W = st.get(f"{HEAD}.weight")
    q = Linear(W, x, 1 / norm2(x), a.damp)
    save(HEAD, q)
    y, ref = q(x[:512]), x[:512] @ W.to(DEV).T
    print(f"head output error {float(((y - ref).pow(2).sum(1) / ref.pow(2).sum(1)).mean().sqrt()):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "quantize"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="calibration passes: written by collect, read by quantize")
    ap.add_argument("--engine", help="collect: any engine file; its replies are the calibration text")
    ap.add_argument("--steps", type=int, default=5, help="collect: denoise steps kept per block")
    ap.add_argument("--out", help="quantize: directory for the codes")
    ap.add_argument("--damp", type=float, default=0.03)
    a = ap.parse_args()
    {"collect": collect, "quantize": quantize}[a.cmd](a)


if __name__ == "__main__":
    main()
