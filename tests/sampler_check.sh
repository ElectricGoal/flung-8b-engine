#!/usr/bin/env bash
# Sampler A/B on identical logits: tests/sampler_check.sh BASE_BIN FORCE_DIR [OUT_DIR] [NEW_BIN]
# FORCE_DIR holds tools/golden_to_raw.py output (ids.txt, meta.json, force.raw). Both engines run teacher-forced with the
# fp16 head and trunk (--no-a8), so their logits are bit-identical; argmax must match exactly and x0 (the weighted sum of
# the kept embeddings) up to fp32 rounding, for the default sampler, high temperature, top-p 1 and a tiny nucleus cap.
set -e
cd "$(dirname "$0")/.."
base=$1; f=$2; o=${3:-$f}; new=${4:-build/flung_engine}
steps=$(python3 -c "import json;print(json.load(open('$f/meta.json'))['steps'])")
run() {  # tag bin env opts
  flock /tmp/flung-gpu.lock timeout 110 env $3 $2 out/flung8b.eng --steps $steps --max-new 128 --no-a8 $4 \
    --force $f/force.raw --step-dump $o/sc_$1.bin < $f/ids.txt > /dev/null 2> $o/sc_$1.err || { echo "$1 failed, see $o/sc_$1.err"; exit 1; }
}
for c in "def;;" "t15;;--temperature 1.5" "p1;;--top-p 1.0" "cap4;FLUNG_NUCLEUS_CAP=4;"; do
  IFS=';' read -r tag env opts <<< "$c"
  run base_$tag $base "$env" "$opts"
  run new_$tag $new "$env" "$opts"
  .venv/bin/python - $o/sc_base_$tag.bin $o/sc_new_$tag.bin $tag <<'EOF'
import sys
import numpy as np
sys.path.insert(0, "tests")
from compare_golden import read_steps
a, b = read_steps(sys.argv[1]), read_steps(sys.argv[2])
assert len(a) == len(b) and a, (len(a), len(b))
am = all((x[3] == y[3]).all() for x, y in zip(a, b))
rel = max(float(np.abs(x[4] - y[4]).max() / (np.abs(x[4]).max() + 1e-30)) for x, y in zip(a, b))
ok = am and rel < 1e-5
print(f"{sys.argv[3]:5s} steps {len(a)}  argmax identical {am}  x0 max rel diff {rel:.2e}  {'OK' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
EOF
done
