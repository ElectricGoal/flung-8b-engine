"""Do RPBH-rotated FLUNG activations follow the N(0, 1/d) marginal OrbitQuant's fixed codebook assumes? (CPU, bf16 weights)

  python ref/orbit_marginals.py golden/natalia_s64 [layers]

Recomputes the inputs of the four trunk linears of the given blocks from the golden per-block dumps (last prefill chunk and
denoise block 0 step 0; the prompt must fit in one chunk), in fp32. Per linear type: z = sqrt(d) x' / |x'| per token, pooled
excess kurtosis, the share of coordinates outside the paper's 4-bit codebook (|z| > 2.73) and outside the MSE-optimal 8-bit
uniform grid (|z| > 3.94), the mean per-token max |z|, and the relative error of each token quantizer. Same for weight rows.
"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import convert as cv  # noqa: E402
import orbit as O  # noqa: E402

D, NH, HD = 3584, 56, 64


def ln_mod(h, shift, scale):
    return (1 + scale) * F.layer_norm(h, (D,), eps=1e-6) + shift


def rope(x, pos):  # x [n, NH, HD], pairs (2i, 2i+1)
    omega = 1.0 / (10000 ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    a = pos.double()[:, None] * omega
    c, s = torch.cos(a).float()[:, None], torch.sin(a).float()[:, None]
    x0, x1 = x[..., 0::2], x[..., 1::2]
    return torch.stack([c * x0 - s * x1, s * x0 + c * x1], -1).flatten(-2)


def rms_norm(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w


def block_inputs(st, i, h, c, pos, past=None):
    """Inputs of qkv, proj, mlp.0, mlp.2 for block i on rows h [n, D]; returns (inputs, (k, v)) with k, v after norm/RoPE."""
    W = lambda n: st.get(f"blocks.{i}.{n}")
    m = cv.modulation_rows(st, i, c)[0]  # [6, D]
    x1 = ln_mod(h, m[0], m[1])
    qkv = (x1 @ W("attn.qkv.weight").t()).view(-1, 3, NH, HD)
    q = rope(rms_norm(qkv[:, 0], W("attn.norm.query_norm.scale")), pos)
    k = rope(rms_norm(qkv[:, 1], W("attn.norm.key_norm.scale")), pos)
    v = qkv[:, 2]
    kk, vv = (k, v) if past is None else (torch.cat([past[0], k]), torch.cat([past[1], v]))
    o = F.scaled_dot_product_attention(q.transpose(0, 1), kk.transpose(0, 1), vv.transpose(0, 1)).transpose(0, 1).reshape(-1, D)
    hm = h + m[2] * (o @ W("attn.proj.weight").t())
    x2 = ln_mod(hm, m[3], m[4])
    g = x2 @ W("mlp.0.weight").t()
    u = F.silu(g[:, :9600]) * g[:, 9600:]
    return {"attn.qkv": x1, "attn.proj": o, "mlp.0": x2, "mlp.2": u}, (k, v)


def stats(x, perm=True, mix=False):
    d = x.shape[-1]
    p, s = O.rpbh(d)
    if mix == "twice":  # a second RPBH round (own permutation and signs) instead of the dense block mixing
        p2, s2 = O.rpbh(d, 1)
        xr = O.rotate(O.rotate(x, p, s), p2, s2)
    else:
        xr = O.rotate(x, p if perm else None, s, q=O.mix(d) if mix else None)
    z = xr * math.sqrt(d) / xr.norm(dim=-1, keepdim=True).clamp(min=1e-30)
    m2, m4 = z.pow(2).mean(), z.pow(4).mean()
    rel = lambda q: float((q - xr).norm() / xr.norm())
    return {"kurt": float(m4 / m2**2 - 3), "out4": float((z.abs() > 2.7326).float().mean()), "out8": float((z.abs() > 3.94).float().mean()),
            "zmax": float(z.abs().amax(-1).mean()), "a4norm": rel(O.quant_rows(xr, 4, "uniform")), "a4abs": rel(O.quant_rows(xr, 4, "absmax")),
            "a8norm": rel(O.quant_rows(xr, 8, "uniform")), "a8abs": rel(O.quant_rows(xr, 8, "absmax"))}


@torch.no_grad()
def main():
    run = Path(sys.argv[1])
    layers = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 8, 16, 24, 33]
    torch.set_num_threads(6)
    man = json.loads((run / "manifest.json").read_text())
    n, pad = len(man["prompt_ids"]), man["pad"]
    assert n <= 128 - pad or n <= 128, "prompt must fit in one chunk"
    hp, hd = load_file(str(run / "hidden_clean_lastprefill.safetensors")), load_file(str(run / "hidden_denoise_b0s0.safetensors"))
    st = cv.SafeTensors(str(Path(cv.os.environ.get("FLUNG_MODEL_DIR", "models/flung-8b")) / "model.safetensors"))
    s0 = man["steps"][0]
    c_clean = cv.time_mlp(st, "time_embed", torch.zeros(1))
    c_den = cv.time_mlp(st, "time_embed", torch.tensor([float(s0["sigma"])])) + cv.time_mlp(st, "ref_time_embed", torch.tensor([float(s0["t_next"])]))
    pos_p, pos_d = torch.arange(pad, pad + n), torch.arange(*s0["positions"])
    acc = {}
    for i in layers:
        key = "h_in" if i == 0 else f"h_{i - 1:02d}"
        xp, kv = block_inputs(st, i, hp[key].float(), c_clean, pos_p)
        xd, _ = block_inputs(st, i, hd[key].float(), c_den, pos_d, kv)
        for name in xp:
            x = torch.cat([xp[name], xd[name]])
            for tag, perm, mix in (("rpbh", True, False), ("noperm", False, False), ("mix", True, True), ("twice", True, "twice")):
                r = stats(x, perm, mix)
                acc.setdefault((name, tag), []).append(r)
                if tag == "rpbh":
                    print(f"L{i:02d} {name:9s} " + " ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
            if i == layers[0]:  # weight rows, rotated: what the per-row grid sees
                w = st.get(f"blocks.{i}.{name}.weight")[:2048]
                wr = O.rotate(w)
                z = wr * math.sqrt(w.shape[1]) / wr.norm(dim=-1, keepdim=True)
                print(f"L{i:02d} {name:9s} weight rows: kurt {float(z.pow(4).mean() / z.pow(2).mean() ** 2 - 3):.4f} "
                      f"out4 {float((z.abs() > 2.7326).float().mean()):.5f} zmax {float(z.abs().amax(-1).mean()):.3f}", flush=True)
    print("mean over layers (rows: prefill + denoise tokens); gaussian: kurt 0, out4 0.0063, out8 8.1e-05")
    for (name, tag), rs in acc.items():
        print(f"{name:9s} {tag:6s} " + " ".join(f"{k} {sum(r[k] for r in rs) / len(rs):.4f}" for k in rs[0]))


if __name__ == "__main__":
    main()
