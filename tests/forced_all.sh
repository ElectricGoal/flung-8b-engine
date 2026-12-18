#!/usr/bin/env bash
# Teacher-forced argmax agreement with all 8 bf16 golden runs (187 denoise steps), one line per run and the
# step-weighted mean: tests/forced_all.sh ENGINE_FILE [engine args]
set -e
cd "$(dirname "$0")/.."
eng=$1; shift
for run in gsm8k0_s32 gsm8k0_s64 humaneval0_s32 humaneval0_s64 chat0_s32 chat0_s64 natalia_s32 natalia_s64; do
  o=out/$run
  [ -f $o/force.raw ] || .venv/bin/python tools/golden_to_raw.py golden/$run $o > /dev/null
  read steps maxnew n < <(python3 -c "import json;m=json.load(open('$o/meta.json'));g=json.load(open('golden/$run/manifest.json'));print(m['steps'],m['max_new'],len(g['steps']))")
  build/flung_engine "$eng" --steps $steps --max-new $maxnew "$@" --force $o/force.raw --step-dump $o/steps_forced.bin < $o/ids.txt > /dev/null 2>&1
  a=$(.venv/bin/python tests/compare_golden.py steps golden/$run $o/steps_forced.bin 2>/dev/null | tail -1 | sed 's/mean argmax agreement \([0-9.]*\);.*/\1/')
  echo "$run $n $a"
  sum=$(python3 -c "print(${sum:-0} + $n * $a)"); cnt=$(( ${cnt:-0} + n ))
done
python3 -c "print('all $cnt steps: %.4f' % ($sum / $cnt))"
