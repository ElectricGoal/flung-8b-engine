#!/usr/bin/env bash
# evals.sh TAG ENGINE [LIMIT [TASKS]]: GSM8K (first 200, or LIMIT) and HumanEval (all 164, or LIMIT), seed 1973, 64 steps.
# Rows go to eval/results/engine_TAG_{gsm8k,humaneval}_s64.jsonl; finished items are skipped on a rerun with the same tag.
cd "$(dirname "$0")/../.."
tag=$1; eng=$2; lim=${3:+--limit $3}; [ "$3" = 0 ] && lim=
for t in ${4:-gsm8k humaneval}; do
  he=; [ $t = humaneval ] && he=--he-all
  python eval/engine_eval.py --bin build/flung_engine --engine "$eng" --tag "$tag" --task $t $he --steps 64 --seeds ${SEEDS:-1973} $lim 2>&1 | tail -2
done
