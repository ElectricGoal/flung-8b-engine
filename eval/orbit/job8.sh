#!/usr/bin/env bash
# Seeds 1974 and 1975 for the accurate orbit variant (for eval/compare.py, which pairs three seeds).
cd "$(dirname "$0")/../.."
read acc fast < out/picked.txt
SEEDS=1974,1975 bash eval/orbit/evals.sh orbit_${acc}_f out/flung8b_orbit_$acc.eng 0
