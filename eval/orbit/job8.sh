#!/usr/bin/env bash
# Seeds 1974 and 1975 for the accurate orbit variant; recall cells 4000/start and 6000/middle (fp8 KV, as the published ones).
cd "$(dirname "$0")/../.."
read acc fast < out/picked.txt
for n in $acc $fast; do
  python eval/recall.py --engine out/flung8b_orbit_$n.eng --tag orbit_${n}_f --kv-fp8 --sizes 4000 --places start 2>&1 | tail -1
  python eval/recall.py --engine out/flung8b_orbit_$n.eng --tag orbit_${n}_f --kv-fp8 --sizes 6000 --places middle 2>&1 | tail -1
done
SEEDS=1974,1975 bash eval/orbit/evals.sh orbit_${acc}_f out/flung8b_orbit_$acc.eng 0
