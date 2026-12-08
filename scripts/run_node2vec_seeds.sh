#!/usr/bin/env bash
# Node2Vec + Random Forest over several model seeds on the fixed release split.
# The split itself is not re-drawn: only the walks, Word2Vec, negatives and forest change.
set -euo pipefail
cd "$(dirname "$0")/.."
# Rebuild the February chemical-gene file if it is missing (it is the largest file).
if [ ! -f data/raw_feb/chem_gene.csv ]; then
  python3 scripts/prepare_data.py --downloads "${DOWNLOADS:-/mnt/user-data/uploads}" --out data
fi
for seed in 13 21 34 55 89; do
  out="results/node2vec_rf_seed${seed}.json"
  if [ -f "$out" ]; then echo "skip $out"; continue; fi
  PYTHONPATH=src python3 -m dtd.models.node2vec_rf --seed "$seed" --out "$out"
done
echo ALL_DONE
