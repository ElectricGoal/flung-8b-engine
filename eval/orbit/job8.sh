#!/usr/bin/env bash
# Final binary: speed back to back (one GSM8K prompt, no early stop, fp8 KV) and time per op; the baselines' recall cells;
# then whatever job 7 left of the accurate variant's seeds 1974 and 1975, and the same seeds for the fast variant.
cd "$(dirname "$0")/../.."
read acc fast < out/picked.txt
for i in 1 2 3; do for e in orbit_$acc orbit_$fast orbit_a4t2 svdq gptq; do
  printf "%s " $e; ENG=out/flung8b_$e.eng tests/bench.sh out/gsm8k0_s64/ids.txt 64 1973 --stable-stop 0 --kv-fp8 --max-new 128
done; done
for e in orbit_$acc orbit_$fast svdq; do echo "== profile $e"
  FLUNG_PROFILE=1 build/flung_engine out/flung8b_$e.eng --max-new 128 --stable-stop 0 < out/gsm8k0_s64/ids.txt 2>&1 | grep -v "^{" | tail -16
done
for e in svdq gptq; do  # the baselines' recall cells in this slot too (the published ones are from older binaries)
  python eval/recall.py --engine out/flung8b_$e.eng --tag orbit_b_$e --kv-fp8 --sizes 4000 --places start 2>&1 | grep done
  python eval/recall.py --engine out/flung8b_$e.eng --tag orbit_b_$e --kv-fp8 --sizes 6000 --places middle 2>&1 | grep done
done
SEEDS=1974,1975 bash eval/orbit/evals.sh orbit_${acc}_f out/flung8b_orbit_$acc.eng 0
SEEDS=1974,1975 bash eval/orbit/evals.sh orbit_${fast}_f out/flung8b_orbit_$fast.eng 0
