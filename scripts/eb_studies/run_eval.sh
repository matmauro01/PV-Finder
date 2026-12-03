#!/bin/bash
# Evaluate one EB model with the frozen HL-LHC chain on non-test events only:
#   r16638 entries 0-24,999 (no density model trained on this file), and
#   r16443 entries 25,000-49,999 (outside the final test set, entries 0-24,999).
# The final test set is never read here.
#
# Usage (repo root, inside tmux):
#   NAME=prod    DEVICE=0 bash scripts/eb_studies/run_eval.sh   # production s8
#   NAME=seed7   DEVICE=0 bash scripts/eb_studies/run_eval.sh
#   NAME=bplus   DEVICE=2 bash scripts/eb_studies/run_eval.sh
#   NAME=bminus  DEVICE=3 bash scripts/eb_studies/run_eval.sh
#   NAME=bins002 DEVICE=1 bash scripts/eb_studies/run_eval.sh   # INTEGRAL=0.372 default
# Every model is taken at Phase-2 step 450,000, the step of the frozen
# production checkpoint (override with CKPT=...).
set -euo pipefail
cd /data/home/matmauro/codice/PV-Finder
source venv/bin/activate
ulimit -v 67108864
: "${NAME:?}" "${DEVICE:?}"
W=model_weights/eb_studies_2026-12
STEP=${STEP:-450000}
case "$NAME" in
  prod) DEF=model_weights/hllhc_alleta_v6_s8_1p1ep_phase2_step_${STEP}_fullstate.pth ;;
  *) DEF=$W/eb_s8_${NAME}_phase2_step_${STEP}_fullstate.pth ;;
esac
CKPT=${CKPT:-$DEF}
OUT=outputs/11_29_2026_output/eb_studies/eval/${NAME}
ROOT_DIR=data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026
EXTRA=()
if [ "$NAME" = bins002 ]; then
  # 0.02 mm bins, target stored as a density per 0.04 mm, so heights match the
  # nominal and bin sums double: integral 2 x 0.186, width 6 bins, centroid
  # +-6 bins (the same physical sizes as 3 bins at 0.04 mm).
  I=${INTEGRAL:-0.372}
  EXTRA=(--n-bins 2000 --width-bins 6 --integral-threshold "$I" --integral-threshold-res "$I" --centroid-halfwidth 6)
  OUT=${OUT}_int${I}
fi
run() {
  local tag=$1 start=$2 stop=$3 dir=$OUT/$1
  mkdir -p "$dir"
  python -u scripts/eb_studies/eval_variant.py "${EXTRA[@]}" --regime hllhc \
    --root "$ROOT_DIR/ATLAS_PVFinderData_601229_e8481_s4494_${tag}_PU200.root" \
    --e2e-model "$CKPT" --e2e-type v2 --e2e-unet-channels 80 --e2e-latent-channels 1 \
    --e2e-hidden 128 128 128 128 128 --entry-start "$start" --entry-stop "$stop" \
    --mu-min 185 --mu-max 215 --save-histograms --device "$DEVICE" \
    --output-dir "$dir" --dataset-name "EB study ${NAME} ${tag} ${start}-${stop}" \
    > "$dir/eval.log" 2>&1 && touch "$dir/DONE"
}
echo "$(date) eval $NAME: $CKPT"
run r16638 0 25000 &
run r16443 25000 50000 &
wait
echo "$(date) eval $NAME done"
