#!/usr/bin/env bash
# Rotation-kernel cost (N=32 calls); full GSM8K (200) for orbit_a4t2, SVDQ, orbit_mix, GPTQ v1 back to back; full HumanEval
# (164) for the two orbit engines. Seed 1973, 64 steps; the first 50 items of the orbit engines are reused from job 4.
cd "$(dirname "$0")/../.."
for c in 10752_3584_4_1_1 3584_3584_4_1_1 3584_3584_4_1_2 3584_9600_4_1_1 3584_9600_4_1_2 3584_9600_8_0_1; do
  sp=1; case $c in 3584_*) sp=2;; esac
  build/test_orbit out/t/o_$c.bin $sp
done
bash eval/orbit/evals.sh orbit_a4t2 out/flung8b_orbit_a4t2.eng 0 gsm8k
bash eval/orbit/evals.sh orbit_b_svdq out/flung8b_svdq.eng 0 gsm8k
bash eval/orbit/evals.sh orbit_mix out/flung8b_orbit_mix.eng 0 gsm8k
bash eval/orbit/evals.sh orbit_b_gptq out/flung8b_gptq.eng 0 gsm8k
bash eval/orbit/evals.sh orbit_a4t2 out/flung8b_orbit_a4t2.eng 0 humaneval
bash eval/orbit/evals.sh orbit_mix out/flung8b_orbit_mix.eng 0 humaneval
