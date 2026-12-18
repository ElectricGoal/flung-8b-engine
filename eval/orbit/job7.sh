#!/usr/bin/env bash
# Full GSM8K 200 + HumanEval 164 (seed 1973, 64 steps) of the fast orbit variant picked in job 6 and of GPTQ v1, back to back.
cd "$(dirname "$0")/../.."
read acc fast < out/picked.txt
bash eval/orbit/evals.sh orbit_${fast}_f out/flung8b_orbit_$fast.eng 0
bash eval/orbit/evals.sh orbit_b_gptq out/flung8b_gptq.eng 0
