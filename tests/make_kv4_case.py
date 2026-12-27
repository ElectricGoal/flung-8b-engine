#!/usr/bin/env python3
"""Int4 KV cache case for tests/test_kv4.cu: make_kv4_case.py OUT PAD BLOCKS N: BLOCKS committed blocks (the first starts at RoPE
position PAD), then a current block of N tokens. Header (PAD, BLOCKS, N), per block K and V fp16 [56, 128, 64] (rows beyond the
block's tokens: zero), Q fp16 [56, 128, 64], expected attention output f32 [128, 3584], with the cache quantized here."""
import math, os, struct, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import orbit as O

NH, HD = 56, 64
SIGN = torch.tensor([-1.0 if 0x9E3779B97F4A7C15 >> c & 1 else 1.0 for c in range(HD)], dtype=torch.float64)  # KV4_SIGNS of src/attn.cu


def quant_k(k):
    """k [NH, n, 64]: 4-bit asymmetric per channel over the block's tokens, fp16 scale and minimum."""
    lo, hi = k.amin(1, keepdim=True), k.amax(1, keepdim=True)
    s, m = ((hi - lo) / 15).half().double(), lo.half().double()
    return ((k - m) / s.clamp(min=1e-30)).round().clamp(0, 15) * s + m


def quant_v(v):
    """v [NH, n, 64]: rotated (H D v / 8), midrise grid, one scale per token, bias corrected (|v|^2 / <q, v>), fp16 scale; rotated back."""
    v = O.fwht(v * SIGN)
    q = torch.floor(v / (v.norm(dim=-1, keepdim=True) / math.sqrt(HD) * O.uniform_step(4)).clamp(min=1e-30)).clamp(-8, 7) + 0.5
    q = q * (v.pow(2).sum(-1, keepdim=True) / (q * v).sum(-1, keepdim=True).clamp(min=1e-30)).half().double()
    return O.fwht(q) * SIGN


def main(out, pad, blocks, n):
    torch.manual_seed(pad)
    sizes = [128 - pad] * (blocks > 0) + [128] * (blocks - 1) + [n]
    off = torch.randn(NH, 1, HD) * 2  # channels with a constant offset, as real keys have
    K = [(torch.randn(NH, m, HD) + off).half() for m in sizes]
    V = [(torch.randn(NH, m, HD) * torch.exp(torch.randn(NH, m, 1))).half() for m in sizes]
    Q = (torch.randn(NH, 128, HD) + 0.3 * off).half()
    kq = torch.cat([quant_k(k.double()) for k in K[:-1]] + [K[-1].double()], 1)
    vq = torch.cat([quant_v(v.double()) for v in V[:-1]] + [V[-1].double()], 1)
    o = torch.softmax(Q.double() @ kq.transpose(1, 2) / 8, -1) @ vq
    full = torch.softmax(Q.double() @ torch.cat(K, 1).double().transpose(1, 2) / 8, -1) @ torch.cat(V, 1).double()
    print("quantization error of this case:", float((o - full).norm() / full.norm()))
    with open(out, "wb") as f:
        f.write(struct.pack("<iii", pad, blocks, n))
        for t in [t for kv in zip(K, V) for t in kv]:
            f.write(torch.cat([t, torch.zeros(NH, 128 - t.shape[1], HD).half()], 1).contiguous().numpy().tobytes())
        f.write(Q.contiguous().numpy().tobytes())
        f.write(o.transpose(0, 1).reshape(128, NH * HD).float().contiguous().numpy().tobytes())


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:5]))
