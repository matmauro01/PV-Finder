#!/bin/bash
# Start a variant's training only once ALL its target shards are complete
# (DONE.json written by build_full_targets.py). Usage: wait_and_run.sh <variant>
V=$1
D=~/codice/PV-Finder/outputs/11_29_2026_output/eb_studies/targets_full/$V/DONE.json
until [ -f "$D" ]; do sleep 30; done
echo "$(date) targets complete for $V"
exec bash ~/codice/PV-Finder/scripts/eb_studies/run_variant.sh "$V"
