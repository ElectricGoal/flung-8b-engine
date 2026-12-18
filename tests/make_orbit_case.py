#!/usr/bin/env python3
"""OrbitQuant GEMM case for tests/test_orbit.cu: make_orbit_case.py OUT N K.
Header (N, K, hlog, step as f32), x fp16 [128, K], perm i32 [K], sign f32 [K], packed W, wc f32 [N, 2], expected C f32 [128, N]
with the same int4 activations as the kernel (emulated here), so the check is the kernel's own error."""
import math, os, struct, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert as cv
import orbit as O


def main(out, n, k):
    torch.manual_seed(k)
    x = (torch.randn(128, k) * torch.exp(torch.randn(k))).half()  # outlier channels
    x[3] = 0  # an all-zero row (padding)
    w = torch.randn(n, k) * 0.02
    perm, sign = O.rpbh(k)
    u, wc, _ = cv.orbit_quant(w, perm, sign)
    step = O.uniform_step(4)
    xr = O.rotate(x.double(), perm, sign.double())
    sx = xr.norm(dim=1, keepdim=True) / math.sqrt(k) * step
    xq = (torch.floor(xr / sx.clamp(min=1e-300)).clamp(-8, 7) + 0.5) * sx
    wq = (u.double() - 7.5) * wc[:, :1].double()
    c = xq @ wq.t()
    print("quantization error of this case (vs x W^T):", float((c - x.double() @ w.double().t()).norm() / (x.double() @ w.double().t()).norm()))
    with open(out, "wb") as f:
        f.write(struct.pack("<iiif", n, k, O.block_size(k).bit_length() - 1, step))
        for t in (x, perm.to(torch.int32), sign.float(), cv.pack_a4(u), wc.float(), c.float()):
            f.write(t.contiguous().view(torch.uint8).numpy().tobytes())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
