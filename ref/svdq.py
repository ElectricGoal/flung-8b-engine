"""Noise-aware SVDQuant: 4-bit weights for one linear, y = W x, with 4- or 8-bit activations and a 16-bit low-rank branch.

Runtime (src/gemm_a4.cu):  y = R z + U (V x),  z = Q4(x / s); with abits = 8, z = Q8(x) and groups of 128 (src/gemm_a8.cu)
  z   signed int4 per token and group of 64 inputs, scale = (largest-magnitude value) / -8, so all 16 codes are used
  R   uint4 weights, one (scale, min) per output and group of 64 inputs
  V,U rank-r branch on the unquantized x

Everything is fitted to the output error E|W x - U V x - R z|^2 on recorded inputs, with z the real 4-bit activations
(second moments Hxx = E x x', Hxz = E x z', Hzz = E z z'), not to the weight error:
  s       picked per linear from a grid by the measured activation error through W
  U V     start: the rank-r part of W that matters most under the activation noise
  R       GPTQ with Hessian Hzz on the least-squares target (W - U V) Hxz Hzz^-1
  U V     refit in closed form (reduced-rank regression) with R fixed; R and U V alternate, best iterate wins
"""

from __future__ import annotations

import torch

import quant as Q

GROUP = 64
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def act_int4(x: torch.Tensor, group: int = GROUP) -> torch.Tensor:
    """Dequantized signed int4 of x [..., K]. Mirrors quant_act4_kernel."""
    g = x.float().unflatten(-1, (-1, group))
    hi, lo = g.amax(-1, keepdim=True), g.amin(-1, keepdim=True)
    m = torch.where(hi >= -lo, hi, lo)  # value of largest magnitude, ties -> positive
    sc = torch.where(m.abs() < 1e-20, torch.ones_like(m), m / -8)
    return ((g / sc).round().clamp(-8, 7) * sc).flatten(-2)


def act(x: torch.Tensor, abits: int) -> torch.Tensor:
    return act_int4(x) if abits == 4 else Q.act_int8(x.unflatten(-1, (-1, Q.GROUP))).flatten(-2)


def smooth_factors(x: torch.Tensor, w: torch.Tensor):
    """Candidate per-input scales s = xrms^a / wrms^(1-a), plus s = 1."""
    xr = x.float().pow(2).mean(0).sqrt().clamp_min(1e-6)
    wr = w.float().pow(2).mean(0).sqrt().clamp_min(1e-6)
    yield "none", torch.ones_like(xr)
    for a in ALPHAS:
        s = xr**a / wr ** (1 - a)
        yield f"a{a}", s / s.log().mean().exp()


def _chol(h: torch.Tensor, damp: float) -> torch.Tensor:
    """Cholesky factor of h + damp * mean(diag h), fp64; more damping if h (summed in fp32) is numerically indefinite."""
    h, eye = h.double(), torch.eye(len(h), device=h.device, dtype=torch.float64)
    for d in (damp, damp * 3, damp * 10, damp * 30, damp * 100):
        c, info = torch.linalg.cholesky_ex(h + d * h.diagonal().mean() * eye)
        if not info:
            return c
    raise ValueError(f"second moments are not positive definite even with damping {d}")


def _low_rank(m: torch.Tensor, r: int) -> torch.Tensor:
    """Orthonormal basis [N, r] of the top-r left singular space of m [N, K]."""
    u, _, _ = torch.svd_lowrank(m, q=min(r + 16, *m.shape), niter=4)
    return u[:, :r]


class Moments:
    """Second moments of (x, z) over recorded rows, accumulated in chunks."""

    def __init__(self, x: torch.Tensor, s: torch.Tensor, device, abits: int, chunk: int = 8192):
        k = x.shape[1]
        self.xx, self.xz, self.zz = (torch.zeros(k, k, device=device) for _ in range(3))
        for i in range(0, len(x), chunk):
            xb = x[i:i + chunk].to(device).float()
            zb = act(xb / s, abits)
            self.xx += xb.T @ xb / len(x)
            self.xz += xb.T @ zb / len(x)
            self.zz += zb.T @ zb / len(x)


def quantize_linear(w: torch.Tensor, x: torch.Tensor, rank: int, iters: int = 2, damp: float = 0.01, abits: int = 4) -> dict:
    """w [N, K], x [rows, K] recorded inputs. Returns q, scale, zero (GPTQ convention, group 64), smooth, down, up."""
    dev, group = w.device, GROUP if abits == 4 else Q.GROUP
    w = w.float()
    probe = x[:: max(1, len(x) // 4096)].to(dev).float()
    errs = {}
    for name, s in smooth_factors(probe, w):
        if abits == 8 and name != "none":  # the int8 kernel has no smoothing, and needs none
            break
        errs[name] = (float(((probe - act(probe / s, abits) * s) @ w.T).pow(2).mean()), s)
    smooth_name = min(errs, key=lambda n: errs[n][0])
    s = errs[smooth_name][1]

    h = Moments(x, s, dev, abits)
    cx, cz = _chol(h.xx, damp), _chol(h.zz, damp)
    to_z = torch.cholesky_solve(h.xz.double().T, cz).T.float()  # Hxz Hzz^-1
    to_x = torch.cholesky_solve(h.xz.double(), cx).T.float()  # (Hxx^-1 Hxz)'
    cx = cx.float()
    del cz
    noise = (h.xx.diagonal() - 2 * s * h.xz.diagonal() + s**2 * h.zz.diagonal()).clamp_min(0).sqrt()

    def loss(a, r):  # E|a x - r z|^2
        return float((a @ h.xx * a).sum() - 2 * (a @ h.xz * r).sum() + (r @ h.zz * r).sum())

    ref = float((w @ h.xx * w).sum())
    lr = torch.zeros_like(w)
    up = down = None
    if rank:
        up = _low_rank(w * noise, rank)
        down = up.T @ w
        lr = up @ down
    best = None
    for it in range(max(1, iters)):
        q, sc, z = Q.gptq((w - lr) @ to_z, h.zz, group=group, damp=damp)
        r = Q.int4_dequant(q, sc, z, group)
        if rank:  # rank-r T minimizing E|(w x - r z) - T x|^2
            t = w - r @ to_x
            up = _low_rank(t @ cx, rank)
            down = up.T @ t
            lr = up @ down
        e = loss(w - lr, r) / ref
        if best is None or e < best["rel_mse"]:
            best = {"rel_mse": e, "q": q, "scale": sc, "zero": z, "up": up, "down": down, "iter": it}
        if not rank:
            break
    if rank:  # unit-rms V x, so it fits fp16 whatever the layer's scale is
        t = (best["down"] @ h.xx * best["down"]).sum(1).clamp_min(1e-12).sqrt()
        best["down"], best["up"] = best["down"] / t[:, None], best["up"] * t
    return {**best, "smooth": s, "smooth_name": smooth_name,
            "act_err": {n: e for n, (e, _) in errs.items()}}


def apply(p: dict, x: torch.Tensor) -> torch.Tensor:
    """The quantized linear in float math."""
    x = x.float()
    group = x.shape[1] // p["scale"].shape[1]
    y = act(x / p["smooth"], 4 if group == GROUP else 8) @ Q.int4_dequant(p["q"], p["scale"].float(), p["zero"].float(), group).T
    return y if p["up"] is None else y + (x @ p["down"].float().T) @ p["up"].float().T


def rel_err(y: torch.Tensor, ref: torch.Tensor) -> float:
    return float((y - ref).norm() / ref.norm())


def self_test():
    torch.manual_seed(0)
    k, n = 256, 192
    mix = torch.randn(k, k) / k**0.5 + torch.eye(k)
    gain = torch.ones(k)
    gain[[7, 90]] = torch.tensor([40.0, 15.0])  # massive channels, as in the qkv and down inputs
    draw = lambda m: (torch.randn(m, k) @ mix) * gain
    x, held = draw(8192), draw(2048)
    w = torch.randn(n, k) * 0.02
    ref = held @ w.T

    z = act_int4(x)
    g = x.unflatten(-1, (-1, GROUP))
    old = (g / (g.abs().amax(-1, keepdim=True) / 7)).round() * (g.abs().amax(-1, keepdim=True) / 7)
    assert (z - x).pow(2).mean() < old.flatten(-2).sub(x).pow(2).mean(), "signed-max scale should beat absmax / 7"
    assert torch.equal(act_int4(torch.zeros(2, k)), torch.zeros(2, k))

    plain = rel_err(act_int4(held) @ Q.rtn(w, GROUP).T, ref)
    r0 = quantize_linear(w, x, 0)
    r16 = quantize_linear(w, x, 16)
    e0, e16 = rel_err(apply(r0, held), ref), rel_err(apply(r16, held), ref)
    assert e16 < e0 < plain, (plain, e0, e16)
    assert abs(e16 - r16["rel_mse"] ** 0.5) < 0.2 * e16, "fitted loss does not match the held-out error"
    a8 = [rel_err(apply(quantize_linear(w, x, r, abits=8), held), ref) for r in (0, 16)]
    assert a8[1] < a8[0] < e0, (a8, e0)
    bad = torch.ones(8, 8) - 1e-3 * torch.eye(8)  # indefinite at damp 1e-4, as fp32 moments of real layers can be
    assert torch.isfinite(_chol(bad, 1e-4)).all()
    print(f"svdq self-test ok: held-out output error plain W4A4 {plain:.4f}, rank 0 {e0:.4f}, rank 16 {e16:.4f} "
          f"(smooth {r16['smooth_name']}); W4A8 rank 0 {a8[0]:.4f}, rank 16 {a8[1]:.4f}")


if __name__ == "__main__":
    self_test()
