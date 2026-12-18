#!/usr/bin/env bash
# Full GSM8K 200 + HumanEval 164 (seed 1973, 64 steps) of the fast orbit variant picked in job 6 and of GPTQ v1, back to back;
# then the recall cells 4000/start and 6000/middle (fp8 KV, as the published ones) for both orbit variants.
cd "$(dirname "$0")/../.."
read acc fast < out/picked.txt
bash eval/orbit/evals.sh orbit_${fast}_f out/flung8b_orbit_$fast.eng 0
bash eval/orbit/evals.sh orbit_b_gptq out/flung8b_gptq.eng 0
for n in $acc $fast; do
  python eval/recall.py --engine out/flung8b_orbit_$n.eng --tag orbit_${n}_f --kv-fp8 --sizes 4000 --places start 2>&1 | tail -1
  python eval/recall.py --engine out/flung8b_orbit_$n.eng --tag orbit_${n}_f --kv-fp8 --sizes 6000 --places middle 2>&1 | tail -1
done
# seeds 1974 and 1975 of the accurate variant (eval/compare.py pairs three seeds); resumable if the slot runs out
SEEDS=1974,1975 bash eval/orbit/evals.sh orbit_${acc}_f out/flung8b_orbit_$acc.eng 0
