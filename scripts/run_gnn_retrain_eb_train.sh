#!/usr/bin/env bash
# EB GNN retrains (docs/additional_studies/gnn_retrain_eb_2026-12.md): train one run,
# configs/gnn/config_gnn_ttva_eb_<RUN>.yml (its device_id is the physical GPU).
# Usage (repo root, inside tmux gnneb_<RUN>):  RUN=p2c_std bash scripts/run_gnn_retrain_eb_train.sh [--resume]
# Log: outputs/12_02_2026_output/gnn_retrain_eb/logs/train_<RUN>.log
set -euo pipefail
cd /data/home/matmauro/codice/PV-Finder
source venv/bin/activate
export PYTHONPATH=src
ulimit -v "${VMEM_KB:-100663296}"  # 96 GiB virtual, as the v3 campaign
: "${RUN:?}"
LOG=outputs/12_02_2026_output/gnn_retrain_eb/logs/train_${RUN}.log
python -u -m gnn.training.train_ttva_v3 -c "configs/gnn/config_gnn_ttva_eb_${RUN}.yml" "$@" 2>&1 | tee -a "$LOG"
