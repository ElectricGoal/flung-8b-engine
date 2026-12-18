#!/usr/bin/env bash
# OrbitQuant fake-quant sweep: teacher-forced argmax agreement vs the bf16 layer-major replay (ref/study.py), 4 golden runs.
set -e
cd "$(dirname "$0")/../.."
RUNS=gsm8k0_s32,humaneval0_s32,chat0_s64,natalia_s64
X=$(python3 - <<'PY'
import json
u, l = "uniform", "lloyd"
c = {
 "w4_gptq_a8g": {"orbit": {"rot": False, "w": "gptq", "a": "g128", "abits": 8}},
 "ob_paper_w4a4": {"orbit": {"w": l, "a": l}},
 "ob_uni_w4a4": {"orbit": {"w": u, "a": u}},
 "ob_uni_w4a4abs": {"orbit": {"w": u, "a": "absmax"}},
 "ob_uni_w4a8": {"orbit": {"w": u, "a": u, "abits": 8}},
 "ob_uni_w4a8abs": {"orbit": {"w": u, "a": "absmax", "abits": 8}},
 "ob_uni_w4": {"orbit": {"w": u}},
 "ob_lloyd_w4": {"orbit": {"w": l}},
 "ob_a4_only": {"orbit": {"a": u}},
 "ob_a4abs_only": {"orbit": {"a": "absmax"}},
 "ob_noperm_w4a4": {"orbit": {"w": u, "a": u, "perm": False}},
 "ob_paper_noperm": {"orbit": {"w": l, "a": l, "perm": False}},
 "ob_uni_w4a4_down8": {"orbit": {"w": u, "a": u, "per": {"mlp.2.weight": {"abits": 8}}}},
 "ob_uni_w4a4_pd8": {"orbit": {"w": u, "a": u, "per": {"mlp.2.weight": {"abits": 8}, "attn.proj.weight": {"abits": 8}}}},
 "ob_lloyd_w4_a8": {"orbit": {"w": l, "a": u, "abits": 8}},
 "ob_uni_w4a4abs_down8": {"orbit": {"w": u, "a": "absmax", "per": {"mlp.2.weight": {"abits": 8}}}},
}
print(json.dumps(c))
PY
)
python ref/study.py sweep --golden golden --runs $RUNS --configs w4_rtn,w4_gptq --extra "$X"
