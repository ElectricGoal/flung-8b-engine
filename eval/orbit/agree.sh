#!/usr/bin/env bash
# agree.sh ENGINE RUN...: teacher-forced argmax agreement with the bf16 golden runs (the first step of tests/replay_golden.sh),
# one line per run plus the mean. BIN=build2/flung_engine to use another build.
cd "$(dirname "$0")/../.."
eng=$1; shift; tot=0; n=0
for run in "$@"; do
  o=out/$run
  [ -f $o/force.raw ] || .venv/bin/python tools/golden_to_raw.py golden/$run $o > /dev/null
  steps=$(python3 -c "import json;print(json.load(open('$o/meta.json'))['steps'])")
  maxnew=$(python3 -c "import json;print(json.load(open('$o/meta.json'))['max_new'])")
  ${BIN:-build/flung_engine} $eng --steps $steps --max-new $maxnew --force $o/force.raw --step-dump $o/steps_forced.bin < $o/ids.txt > /dev/null 2>&1
  a=$(.venv/bin/python tests/compare_golden.py steps golden/$run $o/steps_forced.bin 2>&1 | grep -m1 "mean argmax" | awk '{print $4}' | tr -d ';')
  printf "%s %s %s\n" "$(basename $eng .eng)" $run $a; tot=$(python3 -c "print($tot + $a)"); n=$((n + 1))
done
printf "%s mean %.4f\n" "$(basename $eng .eng)" $(python3 -c "print($tot / $n)")
