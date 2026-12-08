#!/usr/bin/env bash
# Train the final model on the earlier-release pairs and save it to artifacts/final.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f data/raw_feb/chem_gene.csv ] || python3 scripts/prepare_data.py --downloads /mnt/user-data/uploads --out data > /dev/null 2>&1
PYTHONPATH=src python3 -m dtd.models.final_model --seed 13
echo FINAL_DONE
