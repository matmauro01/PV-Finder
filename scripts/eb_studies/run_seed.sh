#!/bin/bash
# s8 seed rerun on GPU 0: bash scripts/eb_studies/run_seed.sh [extra args, e.g. --phase1-checkpoint X]
cd ~/codice/PV-Finder && source venv/bin/activate
ulimit -v 268435456
LOG=outputs/11_29_2026_output/eb_studies/logs/console_seed7.log
echo "$(date) start seed7 $*" | tee -a "$LOG"
python -u scripts/eb_studies/train_seed.py -c configs/eb_studies/eb_s8_seed7.yml --seed 7 "$@" 2>&1 | tee -a "$LOG"
echo "$(date) exit seed7 status ${PIPESTATUS[0]}" | tee -a "$LOG"
