#!/usr/bin/env bash
# Final binary (register transform). Agreement over four golden runs (not exam problems) to pick the variants; then the
# full GSM8K 200 + HumanEval 164 (seed 1973, 64 steps) of the more accurate orbit variant and of SVDQ, back to back.
cd "$(dirname "$0")/../.."
CONVERT_THREADS=6 python tools/convert.py $FLUNG_MODEL_DIR out/flung8b_orbit_m8.eng --orbit attn.qkv:4,attn.proj:4,mlp.0:8,mlp.2:8 2>&1 | grep wrote
R="natalia_s64 natalia_s32 chat0_s64 chat0_s32"
for e in orbit_a4t2 orbit_a4t2w orbit_mix orbit_mixw orbit_m8 orbit_m8w svdq gptq; do
  bash eval/orbit/agree.sh out/flung8b_$e.eng $R | tee -a out/agree4.txt
done
pick() { for n in "$@"; do grep "^flung8b_orbit_$n mean" out/agree4.txt | tail -1 | awk -v n=$n '{print $3, n}'; done | sort -rn | head -1 | cut -d' ' -f2; }
acc=$(pick m8 m8w); fast=$(pick a4t2 a4t2w mix mixw)
echo "picked: accurate orbit_$acc, fast orbit_$fast"; echo "$acc $fast" > out/picked.txt
bash eval/orbit/evals.sh orbit_${acc}_f out/flung8b_orbit_$acc.eng 0
bash eval/orbit/evals.sh orbit_b_svdq out/flung8b_svdq.eng 0
