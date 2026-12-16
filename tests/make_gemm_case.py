#!/usr/bin/env python3
"""Write a GEMM test case: header (N, K, bits), A fp16 [128,K], packed W, scale, min, expected C fp32.
With a 4th argument (rank): a W4A4 + low-rank case (ref/svdq.py), header bits 44 and rank, plus inv_smooth, down, up."""
import struct, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert as cv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ref"))

def main(out, n, k, bits):
    torch.manual_seed(bits)
    w = torch.randn(n, k) * 0.02
    a = torch.randn(128, k).half()
    if bits == 16:
        wq = w.half()
        packed, s, m, wd = cv.pack_frags(wq, 16), torch.zeros(0).half(), torch.zeros(0).half(), wq.float()
    else:
        q, s, m = cv.quantize_rtn(w, bits)
        packed, wd = cv.pack_frags(q, bits), cv.dequant(q, s, m)
        # kernel dequant computes q*s+m in fp16: match its rounding
        wd = (q.view(n, k // 128, 128).half() * s.t()[..., None] + m.t()[..., None]).float().view(n, k)
    c = a.double() @ wd.double().t()
    with open(out, "wb") as f:
        f.write(struct.pack("<iii", n, k, bits))
        for t in (a, packed, s, m, c.float()):
            f.write(t.contiguous().view(torch.uint8).numpy().tobytes())

def main_a4(out, n, k, rank):
    from quant import int4_params, int4_quant
    from svdq import act_int4
    torch.manual_seed(rank)
    a = (torch.randn(128, k) * torch.exp(torch.randn(k))).half()
    a[3, :64] = 0  # an all-zero group
    smooth = torch.exp(0.5 * torch.randn(k))
    inv = 1.0 / smooth
    w = torch.randn(n, k) * 0.02
    s, z = int4_params(w, 64)
    q = int4_quant(w, s, z, 64)
    down, up = (torch.randn(rank, k) * 0.02).half(), (torch.randn(n, rank) * 0.1).half()
    t = cv.svdq_tensors(q, s, z, smooth, down, up)
    wd = (q.view(n, k // 64, 64).double() * t["scale"].t().double()[..., None] + t["min"].t().double()[..., None]).view(n, k)
    c = act_int4(a.float() * inv).double() @ wd.t() + (a.double() @ down.double().t()) @ up.double().t()
    with open(out, "wb") as f:
        f.write(struct.pack("<iiii", n, k, 44, rank))
        for x in (a, *(t[i] for i in ("qweight", "scale", "min", "inv_smooth", "down", "up") if i in t), c.float()):
            f.write(x.contiguous().view(torch.uint8).numpy().tobytes())


if __name__ == "__main__":
    n, k, bits = (int(x) for x in sys.argv[2:5])
    main_a4(sys.argv[1], n, k, int(sys.argv[5])) if len(sys.argv) > 5 else main(sys.argv[1], n, k, bits)
