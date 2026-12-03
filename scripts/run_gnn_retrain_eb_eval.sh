#!/usr/bin/env bash
# EB GNN retrains (docs/additional_studies/gnn_retrain_eb_2026-12.md): evaluation of one run once it is DONE.
#   1. chain_inference_v3 on the 7,500 r16443 validation entries (s8 peaks, working_points.py cuts) for the
#      run at its lowest val-loss epoch (EPOCH_<run> overrides) and p2c e1246 (reproduction check);
#      a run with knn_prune in its data_config.json gets the k = 20 graph pruned to its k;
#   2. chain_t_metrics (>= 2-track rule, the v3 campaign t grid);
#   3. p2c reproduction: the new p2c record against the frozen one (phase2_p2c), paired, t = 0.4 and 0.5;
#   4. paired comparisons (scripts/gnn_v3_matched_vs_v2.py) against the frozen p2c and v2 e527 records;
#   5. CPU forward time per PU200 event, one thread, for p2c and every finished retrain; summary.
# Usage (repo root, inside tmux):  RUN=p2c_std_k6 GPU=3 bash scripts/run_gnn_retrain_eb_eval.sh
# (dry run on a partial checkpoint: SKIP_WAIT=1 EPOCH_<run>=k EVAL_DIR=<scratch dir>)
set -euo pipefail
cd /data/home/matmauro/codice/PV-Finder
source venv/bin/activate
export PYTHONPATH=src
ulimit -v "${VMEM_KB:-67108864}"
: "${GPU:?}" "${RUN:?}"
O=${EVAL_DIR:-outputs/12_02_2026_output/gnn_retrain_eb/eval}
W=model_weights/ttva_gnn_eb_20261202
REF=outputs/11_13_2026_output/gnn_v3_campaign/eval/phase2_p2c/metrics
P2C=model_weights/ttva_gnn_v3_20261113/p2c/ttva_v3_p2c_epoch_1246.pt
ROOT=data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026/ATLAS_PVFinderData_601229_e8481_s4494_r16443_PU200.root
ENTRIES=data/run4_all_etas/ttva_graphs/fullmu_v1_20260924/validation_entries.npy
TGRID="0 0.1 0.2 0.3 0.4 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.92 0.94 0.95 0.96 0.97 0.98 0.985 0.99 0.995"
mkdir -p "$O/metrics" "$O/matched" "$O/repro"
[ -n "${SKIP_WAIT:-}" ] || until [ -f "$W/$RUN/DONE" ]; do sleep 120; done
var="EPOCH_$RUN"
ep=${!var:-$(python -c "
import json; rows=[json.loads(l) for l in open('$W/$RUN/learning_curve.jsonl')]
print(min(rows, key=lambda x: x['val_loss'])['epoch'])")}
echo "$RUN: epoch $ep" | tee -a "$O/checkpoints.txt"
python -u -m gnn.evaluation.chain_inference_v3 --root "$ROOT" --entries "$ENTRIES" --candidates s8 \
    --gnn "p2c=$P2C" "$RUN=$W/$RUN/ttva_eb_${RUN}_epoch_${ep}.pt" --out "$O/infer_$RUN" -d "$GPU" \
    2>&1 | tee -a "$O/inference_$RUN.log"
for n in p2c "$RUN"; do
  out=$O/metrics/$n.npz
  [ "$n" = p2c ] && out=$O/metrics/p2c_repro_$RUN.npz
  [ -f "$out" ] || python -u -m gnn.evaluation.chain_t_metrics --infer "$O/infer_$RUN" --gnn "$n" \
      --hs-min-tracks 2 --t-grid $TGRID --workers 8 --out "$out" 2>&1 | tail -2
done
for t in 0.4 0.5; do
  python -u scripts/gnn_v3_matched_vs_v2.py --ref "$REF/p2c.npz" --new "$O/metrics/p2c_repro_$RUN.npz" \
      --ref-t $t --match t=$t --out "$O/repro/p2c_repro_${RUN}_t$t.json" > "$O/repro/p2c_repro_${RUN}_t$t.log" 2>&1
  grep "^match" "$O/repro/p2c_repro_${RUN}_t$t.log" | sed "s/^/p2c reproduction t=$t: /"
done
for spec in "p2c 0.4 trk_pur" "p2c 0.4 t=0.4" "p2c 0.5 t=0.5" "p2c 0.5 trk_pur" \
            "v2e527 0.94 trk_pur" "v2e527 0.94 t=0.4" "v2e527 0.94 t=0.5"; do
  read -r ref rt m <<< "$spec"
  tag=${RUN}_vs_${ref}_t${rt}_${m/=/}
  python -u scripts/gnn_v3_matched_vs_v2.py --ref "$REF/$ref.npz" --new "$O/metrics/$RUN.npz" --ref-t "$rt" \
      --match "$m" --out "$O/matched/$tag.json" > "$O/matched/$tag.log" 2>&1
  grep "^match" "$O/matched/$tag.log" | sed "s/^/$tag: /"
done
gnns=("p2c=$P2C")
for r in p2c_std p2c_std_k6; do
  if [ -f "$W/$r/DONE" ]; then
    e=$(grep "^$r: epoch" "$O/checkpoints.txt" | tail -1 | awk '{print $3}')
    [ -n "$e" ] && gnns+=("$r=$W/$r/ttva_eb_${r}_epoch_${e}.pt")
  fi
done
CUDA_VISIBLE_DEVICES="" python -u scripts/gnn_v3_cpu_timing.py \
    --graphs outputs/11_13_2026_output/gnn_v3_campaign/cpu_timing/r16438_pu200_60evt_s8_graphs.pt \
    --gnn "${gnns[@]}" --reference p2c --out "$O/cpu_timing_after_$RUN.json" 2>&1 | tee "$O/cpu_timing_after_$RUN.log"
python -u scripts/gnn_retrain_eb_summary.py --matched "$O/matched" --timing "$O/cpu_timing_after_$RUN.json" \
    --out "$O/summary_after_$RUN.md"
echo "EVAL $RUN DONE $(date)"
