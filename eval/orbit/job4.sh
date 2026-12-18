#!/usr/bin/env bash
# Cheap check, then the fake-quant sweeps (job3.sh). Cheap check: the first 50 GSM8K and HumanEval problems, seed 1973, 64 steps, for the two engines that passed the replay.
cd "$(dirname "$0")/../.."
for n in mix a8; do bash eval/orbit/evals.sh orbit_$n out/flung8b_orbit_$n.eng 50; done
bash eval/orbit/job3.sh
