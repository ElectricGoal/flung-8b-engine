#!/usr/bin/env python3
"""SoloQ case for tests/test_soloq.cu: make_soloq_case.py OUT MODE [K [STRIDE]], MODE res, head, glu or qkv, then 4 for int4 activations
(glu4) or w8 for 8-bit weights (gluw8). Random codes and scales, expected output computed here from the definition (gemm_soloq.cu) in fp64.
Header (mode, N, K, stride, RoPE position of row 0, valid rows, activation bits, weight bits). Input: res: x fp16 [128, K]; h f32 [128, D]; all but head:
layers 0 and 1 of the modulation fp16 [12, D]. sign f32 [K], packed codes, sw f32 [N], glu and qkv: offset f32 [N]. head: bias f32 [N]. qkv: norm
scales f32 [2, 64], RoPE f32 [256, 32, 2]. Expected: the new h f32 [128, D], logits f32 [128, N], u f32 [128, N / 2], or q, k, v f32
[3, 56, 128, 64]."""
import os, struct, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert as cv
import orbit as O

D, NH, HD = 3584, 56, 64
N = {"res": D, "head": 4096, "glu": 19200, "qkv": 3 * D}


def main(out, mode, k=D, stride=0):
    torch.manual_seed(k)
    abits, bits, mode = 4 if mode[-1] == "4" else 8, 8 if mode.endswith("w8") else 4, mode.rstrip("4").removesuffix("w8")
    n, pos0, valid = N[mode], 77, 100
    h, mod = torch.randn(128, D) * 3 + 1, (torch.randn(12, D) * 0.5).half()
    x = torch.nn.functional.layer_norm(h.double(), (D,), eps=1e-6)
    before, after = {"head": [h]}.get(mode, [h, mod]), []
    if mode == "res":
        x = (torch.randn(128, k) * torch.exp(torch.randn(k))).half()  # outlier channels
        x[3] = 0  # an all-zero row (padding)
        before = [x, *before]
    elif mode in ("qkv", "glu"):  # layer 1: rows 6 to 8 are shift, scale and gate of the attention, 9 to 11 those of the MLP
        r = {"qkv": 6, "glu": 9}[mode]
        x = (1 + mod[r + 1].double()) * x + mod[r].double()
    sign = O.rpbh(k)[1]
    u, sw = torch.randint(0, 1 << bits, (n, k), dtype=torch.uint8), (torch.rand(n) + 1) * 0.16 / (1 << bits)
    off = torch.randn(n if mode in ("glu", "qkv") else 0)
    z = O.rotate(x.double(), O.stride_perm(k) if stride else torch.arange(k), sign.double())
    if abits == 4:
        sx = z.pow(2).mean(1, keepdim=True).sqrt() * 0.34
        z = torch.round(z / sx).clamp(-8, 7) * sx * 1.0117
    else:
        sx = z.abs().amax(1, keepdim=True).clamp(min=1e-300) / 127
        z = torch.round(z / sx) * sx
    y = z @ (u.double() - ((1 << bits) - 1) / 2).t() * sw.double()
    if len(off):
        y += off.double()
    if mode == "res":
        y = h.double() + mod[8].double() * y
    elif mode == "head":
        after = [torch.randn(n)]
    elif mode == "glu":
        y = y.view(128, -1, 2, 16)  # 16 gate and 16 up columns, alternating
        y = (torch.nn.functional.silu(y[:, :, 0]) * y[:, :, 1]).clamp(-65504, 65504).reshape(128, -1)
    elif mode == "qkv":
        norm = torch.rand(2, HD) + 0.5
        a = torch.arange(256).double()[:, None] / 10000 ** (torch.arange(0, HD, 2).double() / HD)
        rope = torch.stack([a.cos(), a.sin()], -1).float()
        after, y = [norm, rope], y.view(128, 3, NH, HD).permute(1, 2, 0, 3).clone()
        t = y[:2] / (y[:2].pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() * norm.double()[:, None, None]
        cs = rope[pos0:pos0 + 128].double()
        y[:2] = torch.stack([cs[..., 0] * t[..., 0::2] - cs[..., 1] * t[..., 1::2], cs[..., 1] * t[..., 0::2] + cs[..., 0] * t[..., 1::2]], -1).flatten(-2)
        y[1:, :, valid:] = 0  # rows that are not written
    with open(out, "wb") as f:
        f.write(struct.pack("<8i", list(N).index(mode), n, k, stride, pos0, valid, abits, bits))
        w = cv.pack_a4(u) if bits == 4 else torch.stack([cv.pack_a4(d).view(-1, 2048) for d in (u >> 4, u & 15)], 1)
        for t in (*before, sign.float(), w, sw, off, *after, y.float()):
            f.write(t.contiguous().view(torch.uint8).numpy().tobytes())


if __name__ == "__main__":
    main(*sys.argv[1:3], *(int(a) for a in sys.argv[3:]))
