#!/usr/bin/env bash
# Fake-quant sweeps 3 and 2 (about 45 s per config).
cd "$(dirname "$0")/../.."
bash eval/orbit/study3.sh 2>&1 | grep -v Warn
bash eval/orbit/study2.sh 2>&1 | grep -v Warn
