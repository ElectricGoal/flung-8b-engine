#!/usr/bin/env bash
# OrbitQuant fake-quant sweep 2: absmax activations (the fixed norm grid clips, study1), per-linear A4 sensitivity, ablations.
set -e
cd "$(dirname "$0")/../.."
RUNS=gsm8k0_s32,humaneval0_s32,chat0_s64,natalia_s64
X=$(python3 - <<'PY'
import json
L, A, Q, P, M0, M2 = "lloyd", "absmax", "attn.qkv.weight", "attn.proj.weight", "mlp.0.weight", "mlp.2.weight"
a4 = lambda *names: {n: {"abits": 4} for n in names}
c = {
 "ob_lloyd_w4a8abs": {"orbit": {"w": L, "a": A, "abits": 8}},
 "ob_unimse_w4a8abs": {"orbit": {"w": "uniform_mse", "a": A, "abits": 8}},
 "ob_lloyd_a4_qkv": {"orbit": {"w": L, "a": A, "abits": 8, "per": a4(Q)}},
 "ob_lloyd_a4_proj": {"orbit": {"w": L, "a": A, "abits": 8, "per": a4(P)}},
 "ob_lloyd_a4_mlp0": {"orbit": {"w": L, "a": A, "abits": 8, "per": a4(M0)}},
 "ob_lloyd_a4_mlp2": {"orbit": {"w": L, "a": A, "abits": 8, "per": a4(M2)}},
 "ob_lloyd_a4_qkv_mlp0": {"orbit": {"w": L, "a": A, "abits": 8, "per": a4(Q, M0)}},
 "ob_lloyd_a4abs_g128": {"orbit": {"w": L, "a": A, "agroup": 128}},
 "ob_lloyd_a4abs_g64": {"orbit": {"w": L, "a": A, "agroup": 64}},
 "ob_lloyd_w4a8abs_noperm": {"orbit": {"w": L, "a": A, "abits": 8, "perm": False}},
 "norot_uni_w4a8abs": {"orbit": {"rot": False, "w": "uniform", "a": A, "abits": 8}},
 "norot_a4abs_only": {"orbit": {"rot": False, "a": A}},
}
print(json.dumps(c))
PY
)
python ref/study.py sweep --golden golden --runs $RUNS --configs none --extra "$X"
