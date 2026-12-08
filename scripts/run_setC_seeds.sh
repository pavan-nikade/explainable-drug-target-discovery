#!/usr/bin/env bash
# Setting C: Node2Vec + Random Forest with pathways above 200 genes removed (95th percentile).
set -uo pipefail
cd "$(dirname "$0")/.."
for seed in 13 21 34 55 89; do
  out="results/setC/node2vec_rf_setC_seed${seed}.json"
  [ -f "$out" ] && { echo "skip $out"; continue; }
  [ -f data/raw_feb/chem_gene.csv ] || python3 scripts/prepare_data.py --downloads /mnt/user-data/uploads --out data > /dev/null 2>&1
  PYTHONPATH=src python3 -m dtd.models.node2vec_rf --seed "$seed" --max-pathway-genes 200 --out "$out"
done
echo SETC_DONE
