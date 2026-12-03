#!/usr/bin/env bash
# EB GNN retrains (docs/additional_studies/gnn_retrain_eb_2026-12.md): data preparation.
#   STEP=prune PART=i NPART=n : prune every n-th k = 20 training shard (offset i) to k = 6
#   STEP=stats RUN=<run>      : input mean/std for configs/gnn/config_gnn_ttva_eb_<RUN>.yml
# Usage (repo root, inside tmux): STEP=prune PART=0 NPART=4 bash scripts/run_gnn_retrain_eb_prep.sh
set -euo pipefail
cd /data/home/matmauro/codice/PV-Finder
source venv/bin/activate
export PYTHONPATH=src
ulimit -v "${VMEM_KB:-67108864}"  # 64 GiB virtual
OUT=outputs/12_02_2026_output/gnn_retrain_eb
SRC=data/run4_all_etas/ttva_graphs/chain_s8_v3_20261113
K6=data/run4_all_etas/ttva_graphs/chain_s8_v3_20261113_k6
mkdir -p "$OUT/logs"
case "${STEP:?}" in
  prune)
    mapfile -t ALL < <(grep -oE "$SRC/[^ ]+\.pt" configs/gnn/config_gnn_ttva_v3_p2c.yml | grep -v validation_monitor)
    SEL=()
    for i in "${!ALL[@]}"; do
      if (( i % ${NPART:?} == ${PART:?} )); then SEL+=("${ALL[$i]}"); fi
    done
    python -u -m gnn.data.knn_prune -k 6 --out-dir "$K6" "${SEL[@]}" 2>&1 | tee -a "$OUT/logs/prune_k6_part${PART}.log"
    ;;
  stats)
    python -u -m gnn.training.input_stats -c "configs/gnn/config_gnn_ttva_eb_${RUN:?}.yml" \
      --every "${EVERY:-5}" --out "$OUT/input_stats_${RUN}.json" 2>&1 | tee -a "$OUT/logs/input_stats_${RUN}.log"
    ;;
  *) echo "unknown STEP $STEP"; exit 1 ;;
esac
