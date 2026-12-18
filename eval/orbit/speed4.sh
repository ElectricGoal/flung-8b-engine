#!/usr/bin/env bash
# 21 alternating rounds with all four weight sets, after measure.sh is done.
set -u
R=/home/toxu/Workspace/orbit; S=/home/toxu/Workspace/flung_infer_engine
export PATH=$S/.venv/bin:/home/toxu/Workspace/relay/toolchain/env/bin:/usr/local/bin:/usr/bin
until grep -q "ALL DONE" $R/logs/measure.log; do sleep 30; done
cd $R/final/repo; ln -sfn $S/out/flung8b_gptq_v2.eng out/flung8b_gptq_v2.eng
run1() { build/flung_engine "$@" < out/gsm8k0_s64/ids.txt 2>/dev/null | python3 -c "import json,sys; r=json.loads(sys.stdin.read()); print('%.2f %d %d' % (r['ms_per_forward'], r['peak_vram_mb'], r['n_tokens']))" 2>/dev/null || echo FAIL; }
for r in $(seq 21); do for f in gptq gptq_v2 svdq orbit; do echo "SPEED $f $r $(run1 out/flung8b_$f.eng --steps 64 --seed 1973 --stable-stop 0 --kv-fp8)"; done; done
echo "$(date +%T) ALL DONE"
