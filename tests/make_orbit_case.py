#!/usr/bin/env python3
"""OrbitQuant GEMM case for tests/test_orbit.cu: make_orbit_case.py OUT N K [ABITS [NORM [ROUNDS]]].
Header (N, K, abits, hlog, step as f32, 16 int8 codebook entries, rounds), x fp16 [128, K], perm i32 [K], sign f32 [K], with 2 rounds
perm2 i32 [K] and sign2 f32 [K], packed W, wc f32 [N, 2], expected C f32 [128, N]
with the same int4 activations as the kernel (emulated here), so the check is the kernel's own error."""
import math, os, struct, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import convert as cv
import orbit as O


def main(out, n, k, abits=4, norm=0, rounds=1):
    torch.manual_seed(k)
    x = (torch.randn(128, k) * torch.exp(torch.randn(k))).half()  # outlier channels
    x[3] = 0  # an all-zero row (padding)
    w = torch.randn(n, k) * 0.02
    perm, sign = O.rpbh(k)
    lut = cv.orbit_lut() if abits == 8 else None
    r2 = O.rpbh(k, 1) if rounds == 2 else None
    u, wc, _ = cv.orbit_quant(w, perm, sign, lut, r2)
    step = O.uniform_step(abits) if norm else 0.0  # the paper's fixed grid, or absmax tokens
    xr = O.rotate(x.double(), perm, sign.double())
    if r2:
        xr = O.rotate(xr, r2[0], r2[1].double())
    if abits == 4:
        sx = xr.norm(dim=1, keepdim=True) / math.sqrt(k) * step if norm else xr.abs().amax(1, keepdim=True) / 7.5
        xq = (torch.floor(xr / sx.clamp(min=1e-300)).clamp(-8, 7) + 0.5) * sx
        wq = (u.double() - 7.5) * wc[:, :1].double()
    else:
        sx = xr.abs().amax(1, keepdim=True) / 127
        xq = torch.round(xr / sx.clamp(min=1e-300)).clamp(-127, 127) * sx
        wq = torch.tensor(lut, dtype=torch.float64)[u.long()] * wc[:, :1].double()
    c = xq @ wq.t()
    print("quantization error of this case (vs x W^T):", float((c - x.double() @ w.double().t()).norm() / (x.double() @ w.double().t()).norm()))
    with open(out, "wb") as f:
        f.write(struct.pack("<iiiif", n, k, abits, O.block_size(k).bit_length() - 1, step))
        f.write(struct.pack("<16bi", *(lut or [0] * 16), rounds))
        for t in (x, perm.to(torch.int32), sign.float(), *((r2[0].to(torch.int32), r2[1].float()) if r2 else ()), cv.pack_a4(u), wc.float(), c.float()):
            f.write(t.contiguous().view(torch.uint8).numpy().tobytes())


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:7]))
