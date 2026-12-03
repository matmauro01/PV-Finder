#!/bin/bash
# Run (or resume) one EB variant: bash scripts/eb_studies/run_variant.sh <variant>
# Resumes from the last Phase-2 epoch checkpoint, or skips Phase 1 if its
# checkpoint exists; does nothing if the final Phase-2 epoch is already saved.
set -u
V=$1
cd ~/codice/PV-Finder && source venv/bin/activate
ulimit -v 268435456  # 256 GB: CUDA + 64 GB sparse target memmaps per worker
CFG=configs/eb_studies/eb_s8_${V}.yml
W=model_weights/eb_studies_2026-12
N=$(python -c "import yaml;print(yaml.safe_load(open('$CFG'))['phase2_epochs'])")
LOG=outputs/11_29_2026_output/eb_studies/logs/console_${V}.log
mkdir -p "$(dirname "$LOG")" "$W"
if [ -f "$W/eb_s8_${V}_phase2_epoch_${N}_fullstate.pth" ]; then
  echo "$V already finished"; exit 0
fi
LAST=$(ls "$W"/eb_s8_${V}_phase2_epoch_*_fullstate.pth 2>/dev/null | sort -V | tail -1)
ARGS=""
if [ -n "$LAST" ]; then
  ARGS="--resume $LAST"
elif [ -f "$W/eb_s8_${V}_phase1_epoch_1_fullstate.pth" ]; then
  ARGS="--phase1-checkpoint $W/eb_s8_${V}_phase1_epoch_1_fullstate.pth"
fi
echo "$(date) start $V $ARGS" | tee -a "$LOG"
python -u scripts/eb_studies/train_variant.py -c "$CFG" $ARGS 2>&1 | tee -a "$LOG"
echo "$(date) exit $V status ${PIPESTATUS[0]}" | tee -a "$LOG"
