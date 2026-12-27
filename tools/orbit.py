"""OrbitQuant (arXiv 2607.02461) primitives, in the form this engine runs: torch, CPU or CUDA.

Rotation (paper eq. 9): Pi_d = blkdiag(H_h D_1, ..., H_h D_{d/h}) P_pi, h = largest power of two dividing d
(3584 -> 512, 9600 -> 128), one (pi, D) per input dimension. x' = Pi x online, W' = W Pi^T offline, W' x' = W x.

Grids, all in units of the row's rms (norm / sqrt(d)), since rotated unit-norm coordinates are ~ N(0, 1/d):
  lloyd   the paper's Lloyd-Max codebook for N(0, 1): non-uniform, no integer kernel can use it
  uniform midrise levels (j + 1/2) * step, j in [-2^(b-1), 2^(b-1)), step MSE-optimal for N(0, 1): what int4/int8
          tensor cores run on (codes j, one scale per row / token)
  absmax  the same midrise levels with step = max|v| / (2^(b-1) - 1/2) per row (no clipping, data-dependent per token)
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch


def block_size(d: int) -> int:
    return d & -d


def stride_perm(d: int) -> torch.Tensor:
    """Input channel of each rotated position: a Hadamard block takes every (d / h)-th channel. Needs no table at run time."""
    h = block_size(d)
    return torch.arange(d).view(h, d // h).T.reshape(-1)


@lru_cache(maxsize=None)
def rpbh(d: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """(perm int64 [d], sign fp32 [d] of +-1), drawn once per dimension; the engine file stores both."""
    g = torch.Generator().manual_seed(1_000_003 * seed + d)
    perm = torch.randperm(d, generator=g)
    sign = torch.randint(0, 2, (d,), generator=g).float() * 2 - 1
    return perm, sign


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard transform (natural order) over the last dim, a power of two."""
    h = x.shape[-1]
    y = x.reshape(-1, h)
    s = 1
    while s < h:
        y = y.view(-1, h // (2 * s), 2, s)
        y = torch.stack([y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]], 2)
        s *= 2
    return y.reshape(x.shape) * (1.0 / math.sqrt(h))


@lru_cache(maxsize=None)
def mix(d: int, seed: int = 0) -> torch.Tensor:
    """Not in the paper: a random orthogonal Q [d/h, d/h] that mixes the d/h Hadamard blocks (Pi' = (Q kron I_h) Pi), so an
    outlier channel spreads over all d coordinates instead of the h of its block. d/h = 7 for 3584, 75 for 9600."""
    g = torch.Generator().manual_seed(1_000_033 * seed + d)
    nb = d // block_size(d)
    q, r = torch.linalg.qr(torch.randn(nb, nb, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float()


def rotate(x: torch.Tensor, perm=None, sign=None, h: int | None = None, q: torch.Tensor | None = None) -> torch.Tensor:
    """x Pi^T over the last dim (rows of W, or tokens). perm=None: block-RHT without the permutation (ablation).
    q: the cross-block mixing of mix(d), applied after the per-block Hadamard."""
    d = x.shape[-1]
    h = h or block_size(d)
    if sign is None:
        perm, sign = rpbh(d)
    y = (x[..., perm.to(x.device)] if perm is not None else x) * sign.to(x.device, x.dtype)
    y = fwht(y.reshape(*x.shape[:-1], d // h, h))
    if q is not None:
        y = torch.einsum("ib,...bj->...ij", q.to(y.device, y.dtype), y)
    return y.reshape(x.shape)


def unrotate(y: torch.Tensor, perm=None, sign=None, h: int | None = None, q: torch.Tensor | None = None) -> torch.Tensor:
    d = y.shape[-1]
    h = h or block_size(d)
    if sign is None:
        perm, sign = rpbh(d)
    y = y.reshape(*y.shape[:-1], d // h, h)
    if q is not None:
        y = torch.einsum("bi,...bj->...ij", q.to(y.device, y.dtype), y)
    z = fwht(y).reshape(*y.shape[:-2], d) * sign.to(y.device, y.dtype)
    if perm is None:
        return z
    out = torch.empty_like(z)
    out[..., perm.to(y.device)] = z
    return out


# ---------------------------------------------------------------- codebooks for N(0, 1)
def _phi(x):
    return torch.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _Phi(x):
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def _mse(levels: torch.Tensor) -> float:
    """E[(X - Q(X))^2] for X ~ N(0, 1), nearest-level Q, levels sorted (float64)."""
    t = torch.cat([torch.tensor([-math.inf], dtype=torch.float64), (levels[1:] + levels[:-1]) / 2,
                   torch.tensor([math.inf], dtype=torch.float64)])
    a, b = t[:-1], t[1:]
    pa, pb = _phi(a.clamp(-40, 40)), _phi(b.clamp(-40, 40))
    Pa, Pb = _Phi(a), _Phi(b)
    # E[(X-c)^2 1{a<X<b}] = (P) (1 + c^2) - 2c (phi(a)-phi(b)) + (a phi(a) - b phi(b))
    ap = torch.where(torch.isinf(a), torch.zeros_like(a), a * pa)
    bp = torch.where(torch.isinf(b), torch.zeros_like(b), b * pb)
    c = levels
    return float(((Pb - Pa) * (1 + c * c) - 2 * c * (pa - pb) + (ap - bp)).sum())


@lru_cache(maxsize=None)
def lloyd_max(bits: int, iters: int = 500) -> torch.Tensor:
    n = 1 << bits
    c = torch.linspace(-2.5, 2.5, n, dtype=torch.float64) * (1 + bits / 4)
    for _ in range(iters):
        t = torch.cat([torch.tensor([-math.inf], dtype=torch.float64), (c[1:] + c[:-1]) / 2,
                       torch.tensor([math.inf], dtype=torch.float64)])
        a, b = t[:-1], t[1:]
        c = (_phi(a.clamp(-40, 40)) - _phi(b.clamp(-40, 40))) / (_Phi(b) - _Phi(a))
    return c


def uniform_levels(bits: int, step: float) -> torch.Tensor:
    n = 1 << bits
    return (torch.arange(-n // 2, n // 2, dtype=torch.float64) + 0.5) * step


@lru_cache(maxsize=None)
def uniform_step(bits: int) -> float:
    """MSE-optimal step of the midrise uniform quantizer for N(0, 1) (golden-section search)."""
    lo, hi = 1e-3, 8.0 / (1 << bits) * 4
    f = lambda s: _mse(uniform_levels(bits, s))
    gr = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    for _ in range(200):
        c, d = b - gr * (b - a), a + gr * (b - a)
        if f(c) < f(d):
            b = d
        else:
            a = c
    return (a + b) / 2


# ---------------------------------------------------------------- fake quantizers (rows = last dim)
def mse_step(v: torch.Tensor, bits: int, mults=torch.linspace(0.7, 1.5, 33)) -> torch.Tensor:
    """Per row: the midrise step (in units of the row's rms) with the least squared error on the row itself. Data-free for
    weights (it looks only at the weight row). [rows, 1]"""
    d, half = v.shape[-1], 1 << (bits - 1)
    rms = v.norm(dim=-1, keepdim=True).clamp(min=1e-30) / math.sqrt(d)
    best, err = None, None
    for m in mults.tolist():
        s = rms * uniform_step(bits) * m
        e = (((v / s).floor().clamp(-half, half - 1) + 0.5) * s - v).pow(2).sum(-1, keepdim=True)
        if best is None:
            best, err = torch.full_like(rms, m), e
        else:
            better = e < err
            best, err = torch.where(better, m, best), torch.where(better, e, err)
    return best * uniform_step(bits)


def quant_rows(v: torch.Tensor, bits: int, grid: str, step: float | None = None, group: int = 0) -> torch.Tensor:
    """Quantize-dequantize every row of v (already rotated) with one scale per row (or per group of `group`). fp32 math."""
    if group:
        return quant_rows(v.unflatten(-1, (-1, group)), bits, grid, step).flatten(-2)
    v = v.float()
    d = v.shape[-1]
    half = 1 << (bits - 1)
    if grid == "uniform_mse":
        s = v.norm(dim=-1, keepdim=True).clamp(min=1e-30) / math.sqrt(d) * mse_step(v, bits)
        return ((v / s).floor().clamp(-half, half - 1) + 0.5) * s
    if grid == "absmax":
        s = v.abs().amax(-1, keepdim=True).clamp(min=1e-30) / (half - 0.5)
        return ((v / s).floor().clamp(-half, half - 1) + 0.5) * s
    rms = v.norm(dim=-1, keepdim=True).clamp(min=1e-30) / math.sqrt(d)
    if grid == "uniform":
        s = rms * (step or uniform_step(bits))
        return ((v / s).floor().clamp(-half, half - 1) + 0.5) * s
    assert grid == "lloyd", grid
    c = lloyd_max(bits).float().to(v.device)
    t = (c[1:] + c[:-1]) / 2
    return c[torch.bucketize(v / rms, t)] * rms


def self_test():
    torch.manual_seed(0)
    for d in (3584, 9600, 256):
        x = torch.randn(5, d)
        assert torch.allclose(unrotate(rotate(x)), x, atol=1e-5), d
        assert torch.allclose(rotate(x).norm(dim=-1), x.norm(dim=-1), rtol=1e-5), d
        w = torch.randn(7, d)
        assert torch.allclose(rotate(x) @ rotate(w).T, x @ w.T, rtol=1e-4, atol=1e-3), d
        p, sg = rpbh(d)
        assert torch.allclose(unrotate(rotate(x, p, sg, q=mix(d)), p, sg, q=mix(d)), x, atol=1e-5), d
        assert torch.allclose(rotate(x, p, sg, q=mix(d)) @ rotate(w, p, sg, q=mix(d)).T, x @ w.T, rtol=1e-4, atol=1e-3), d
    lm = lloyd_max(4)
    assert abs(float(lm[-1]) - 2.7326) < 1e-3 and abs(float(lm[8]) - 0.1284) < 1e-3, lm
    assert abs(_mse(lm) - 0.009497) < 2e-5, _mse(lm)
    s4 = uniform_step(4)
    assert abs(s4 - 0.3352) < 2e-3, s4
    # a fixed spike spread by the rotation: every rotated coordinate of a one-hot row is +-1/sqrt(h)
    e = torch.zeros(1, 3584)
    e[0, 5] = 1
    r = rotate(e)
    assert torch.allclose(r.abs()[r.abs() > 0], torch.tensor(1 / math.sqrt(512))) and (r != 0).sum() == 512
    g = torch.randn(64, 3584)
    for grid, ref in (("lloyd", 0.0095), ("uniform", 0.0116)):
        err = (quant_rows(g, 4, grid) - g).pow(2).mean() / g.pow(2).mean()
        assert abs(float(err) - ref) < 0.001, (grid, float(err))
    print(f"orbit self-test ok: lloyd4 mse {_mse(lm):.6f}, uniform4 step {s4:.4f} mse {_mse(uniform_levels(4, s4)):.6f}, "
          f"uniform8 step {uniform_step(8):.5f} mse {_mse(uniform_levels(8, uniform_step(8))):.3e}")


if __name__ == "__main__":
    self_test()
