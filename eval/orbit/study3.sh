#!/usr/bin/env bash
# Sweep 3: engine-realizable mixes. ref/orbit_marginals.py: rotated qkv / proj / mlp.0 inputs are near-Gaussian (paper's fixed grid
# beats absmax at 4 bits), mlp.2 inputs (SwiGLU output, Hadamard blocks of 128) are heavy-tailed (int8 absmax needed).
set -e
cd "$(dirname "$0")/../.."
RUNS=gsm8k0_s32,humaneval0_s32,chat0_s64,natalia_s64
X=$(python3 - <<'PY'
import json
U, L, A, Q, P, M0, M2 = "uniform", "lloyd", "absmax", "attn.qkv.weight", "attn.proj.weight", "mlp.0.weight", "mlp.2.weight"
a8 = {"w": L, "a": A, "abits": 8}
c = {
 "tw_qpm4n_d4n": {"orbit": {"w": U, "a": U, "abits": 4, "twice": True}},
 "tw2_qpm4n_d4n": {"orbit": {"w": U, "a": U, "abits": 4, "per": {M2: {"twice": True}}}},
 "tw_qpm4n_d8": {"orbit": {"w": U, "a": U, "abits": 4, "twice": True, "per": {M2: a8}}},
 "tw_qm4n_pd8": {"orbit": {"w": U, "a": U, "abits": 4, "twice": True, "per": {M2: a8, P: a8}}},
 "tw_lloyd_w4a8abs": {"orbit": {"w": L, "a": A, "abits": 8, "twice": True}},
 "mix_qpm4n_d8": {"orbit": {"w": U, "a": U, "abits": 4, "per": {M2: a8}}},
 "mix_qm4n_pd8": {"orbit": {"w": U, "a": U, "abits": 4, "per": {M2: a8, P: a8}}},
 "mix_qpm4abs_d8": {"orbit": {"w": U, "a": A, "abits": 4, "per": {M2: a8}}},
 "mix_qpm4n_d8_wmse": {"orbit": {"w": "uniform_mse", "a": U, "abits": 4, "per": {M2: a8}}},
 "mix_qpm4n_d8_noperm": {"orbit": {"w": U, "a": U, "abits": 4, "perm": False, "per": {M2: {**a8, "perm": False}}}},
 "mix_q4n_pmd8": {"orbit": {"w": L, "a": A, "abits": 8, "per": {Q: {"w": U, "a": U, "abits": 4}}}},
 "mix_m4n_qpd8": {"orbit": {"w": L, "a": A, "abits": 8, "per": {M0: {"w": U, "a": U, "abits": 4}}}},
 "mix_qpm4n_d4g128n": {"orbit": {"w": U, "a": U, "abits": 4, "per": {M2: {"agroup": 128}}}},
 "mix_qpm4n_d4g128abs": {"orbit": {"w": U, "a": U, "abits": 4, "per": {M2: {"a": A, "agroup": 128}}}},
}
print(json.dumps(c))
PY
)
python ref/study.py sweep --golden golden --runs $RUNS --configs none --extra "$X"
