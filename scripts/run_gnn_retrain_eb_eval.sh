#!/usr/bin/env bash
# EB GNN retrains (docs/additional_studies/gnn_retrain_eb_2026-12.md): evaluation once both runs are DONE.
#   1. one chain_inference_v3 pass on the 7,500 r16443 validation entries (s8 peaks) for v2 e527, p2c
#      (epoch 1246, as frozen) and the two retrains at their lowest val-loss epoch (EPOCH_<run> overrides);
#      p2c_std_k6 gets the k = 20 graph pruned to k = 6 (its data_config.json);
#   2. chain_t_metrics per model (>= 2-track rule, the v3 campaign t grid);
#   3. paired comparisons (scripts/gnn_v3_matched_vs_v2.py) against p2c and v2 e527;
#   4. CPU forward time per PU200 event, one thread (scripts/gnn_v3_cpu_timing.py).
# Usage (repo root, inside tmux):  GPU=2 bash scripts/run_gnn_retrain_eb_eval.sh
set -euo pipefail
cd /data/home/matmauro/codice/PV-Finder
source venv/bin/activate
export PYTHONPATH=src
ulimit -v "${VMEM_KB:-67108864}"
: "${GPU:?}"
O=outputs/12_02_2026_output/gnn_retrain_eb/eval
W=model_weights/ttva_gnn_eb_20261202
ROOT=data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026/ATLAS_PVFinderData_601229_e8481_s4494_r16443_PU200.root
ENTRIES=data/run4_all_etas/ttva_graphs/fullmu_v1_20260924/validation_entries.npy
TGRID="0 0.1 0.2 0.3 0.4 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.92 0.94 0.95 0.96 0.97 0.98 0.985 0.99 0.995"
mkdir -p "$O/metrics" "$O/matched"
for r in p2c_std p2c_std_k6; do
  until [ -f "$W/$r/DONE" ]; do sleep 120; done
done
gnns=("v2e527=model_weights/ttva_gnn_hllhc_fullmu_v2_20261111/ttva_gat_alleta_k20_fullmu_v2_150k_epoch_527.pyt"
      "p2c=model_weights/ttva_gnn_v3_20261113/p2c/ttva_v3_p2c_epoch_1246.pt")
: > "$O/checkpoints.txt"
for r in p2c_std p2c_std_k6; do
  var="EPOCH_$r"
  ep=${!var:-$(python -c "
import json; rows=[json.loads(l) for l in open('$W/$r/learning_curve.jsonl')]
print(min(rows, key=lambda x: x['val_loss'])['epoch'])")}
  gnns+=("$r=$W/$r/ttva_eb_${r}_epoch_${ep}.pt")
  echo "$r: epoch $ep" | tee -a "$O/checkpoints.txt"
done
python -u -m gnn.evaluation.chain_inference_v3 --root "$ROOT" --entries "$ENTRIES" --candidates s8 \
    --gnn "${gnns[@]}" --out "$O/infer" -d "$GPU" 2>&1 | tee -a "$O/inference.log"
for g in "${gnns[@]}"; do
  n=${g%%=*}
  [ -f "$O/metrics/$n.npz" ] || python -u -m gnn.evaluation.chain_t_metrics --infer "$O/infer" --gnn "$n" \
      --hs-min-tracks 2 --t-grid $TGRID --workers 8 --out "$O/metrics/$n.npz" 2>&1 | tail -2
done
M=$O/metrics
for r in p2c_std p2c_std_k6; do
  for spec in "p2c 0.4 trk_pur" "p2c 0.4 t=0.4" "p2c 0.5 t=0.5" "p2c 0.5 trk_pur" \
              "v2e527 0.94 trk_pur" "v2e527 0.94 t=0.4" "v2e527 0.94 t=0.5"; do
    read -r ref rt m <<< "$spec"
    tag=${r}_vs_${ref}_t${rt}_${m/=/}
    python -u scripts/gnn_v3_matched_vs_v2.py --ref "$M/$ref.npz" --new "$M/$r.npz" --ref-t "$rt" \
        --match "$m" --out "$O/matched/$tag.json" > "$O/matched/$tag.log" 2>&1
    head -1 "$O/matched/$tag.log" | sed "s/^/$tag: /"
  done
done
python -u scripts/gnn_v3_eval_summary.py --metrics v2e527=$M/v2e527.npz p2c=$M/p2c.npz \
    p2c_std=$M/p2c_std.npz p2c_std_k6=$M/p2c_std_k6.npz --out "$O/summary" 2>&1 | tail -3
CUDA_VISIBLE_DEVICES="" python -u scripts/gnn_v3_cpu_timing.py \
    --graphs outputs/11_13_2026_output/gnn_v3_campaign/cpu_timing/r16438_pu200_60evt_s8_graphs.pt \
    --gnn "${gnns[@]}" --reference p2c --out "$O/cpu_timing.json" 2>&1 | tee "$O/cpu_timing.log"
echo "EVAL DONE $(date)"
