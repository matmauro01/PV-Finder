#!/bin/bash
# Evaluate NAME once its Phase-2 step-450,000 checkpoint exists (and is fully written).
# Usage: NAME=bplus DEVICE=2 bash scripts/eb_studies/wait_and_eval.sh
: "${NAME:?}" "${DEVICE:?}"
F=~/codice/PV-Finder/model_weights/eb_studies_2026-12/eb_s8_${NAME}_phase2_step_450000_fullstate.pth
until [ -f "$F" ]; do sleep 60; done
sleep 120  # let torch.save finish
exec bash ~/codice/PV-Finder/scripts/eb_studies/run_eval.sh
