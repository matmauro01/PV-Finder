#!/usr/bin/env bash
# Frozen-chain evaluation of a new ITk physics sample (ROOT PVFinderData ntuples).
#
# Steps (each resumable; rerunning skips finished work):
#   1. inspect   branches, DSID/tags, pile-up, beam spot, track selection, HS,
#                entries the chain cannot process (physics_sample_inspect.py)
#   2. h5        optional (WITH_H5=1): production all-eta HDF5 conversion
#                (root_to_h5.py, hllhc_alleta preset, 1536 tracks/sub, 300 PVs),
#                in the background. Not an input to the evaluation: the note's
#                numbers come from ROOT-direct inference, as here.
#   3. infer     s8 density + frozen peaks + GNN v2 e527 top-1 edges
#                (gnn.evaluation.chain_inference), SHARDS processes per file
#   4. metrics   per-event chain metrics at t = 0 and the frozen t, AMVF on the
#                same events, >= 2-track rule (gnn.evaluation.chain_t_metrics)
#   5. summary   Table 4.1 (physics_sample_pregnn.py), Ch. 7 (physics_sample_chain.py),
#                plots, summary.md / summary.json (physics_sample_report.py)
# Working point, checkpoints and windows come from get_regime("hllhc").
#
# Usage (repo root, inside tmux):
#   SAMPLE=zmumu LABEL='$Z\to\mu\mu$' OUT=outputs/12_03_2026_output/physics_samples/zmumu \
#   DEVICE=1 SHARDS=3 bash scripts/physics_sample_eval.sh file1.root [file2.root ...]
# Options: ENTRIES=<file.npy> (one ROOT only; entry subset), WITH_H5=1,
#   H5_MAX_EVENTS (0 = all), WORKERS (metrics processes, default 12),
#   NOTE_PRE / NOTE_CHAIN (note JSONs: adds the validation table), VMEM_KB.
set -euo pipefail
cd /data/home/matmauro/codice/PV-Finder
source venv/bin/activate
export PYTHONPATH=src
ulimit -v "${VMEM_KB:-33554432}"
: "${SAMPLE:?sample name}" "${OUT:?output dir}"
LABEL=${LABEL:-$SAMPLE}
DEVICE=${DEVICE:-0}
SHARDS=${SHARDS:-1}
WORKERS=${WORKERS:-12}
WITH_H5=${WITH_H5:-0}
H5_MAX_EVENTS=${H5_MAX_EVENTS:-0}
ENTRIES=${ENTRIES:-}
(( $# >= 1 )) || { echo "give the ROOT file(s)"; exit 1; }
ROOTS=("$@")
if [[ -n "$ENTRIES" && ${#ROOTS[@]} -ne 1 ]]; then echo "ENTRIES needs exactly one ROOT"; exit 1; fi
mkdir -p "$OUT"/{infer,metrics,logs,h5}
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/driver.log"; }
read -r GNN_CKPT DENSITY T < <(python -c "from pv_finder.utils.working_points import get_regime as g; r=g('hllhc'); r.require_frozen(); print(r.gnn.checkpoint, r.density.name, r.gnn.t)")
{ echo "git $(git rev-parse HEAD)"; git status --porcelain --untracked-files=no; echo "sample $SAMPLE"; printf 'root %s\n' "${ROOTS[@]}"
  echo "density $DENSITY gnn $GNN_CKPT t $T entries ${ENTRIES:-all} shards $SHARDS device $DEVICE"; } > "$OUT/PROVENANCE.txt"
log "sample $SAMPLE: ${#ROOTS[@]} file(s), density $DENSITY, GNN $GNN_CKPT, t $T"

# 1. inspect
if [[ ! -f "$OUT/inspect.json" ]]; then
    log "inspect"
    python -u scripts/physics_sample_inspect.py --root "${ROOTS[@]}" --out "$OUT/inspect.json" 2>&1 | tee "$OUT/logs/inspect.log"
fi

# 2. optional HDF5 conversion, in the background
H5_PIDS=()
if [[ "$WITH_H5" == 1 ]]; then
    for f in "${ROOTS[@]}"; do
        h5="$OUT/h5/$(basename "$f" .root).h5"
        [[ -f "$h5" ]] && continue
        log "h5 conversion of $(basename "$f") (background, max events $H5_MAX_EVENTS)"
        ( python -u src/pv_finder/data/root_to_h5.py --input "$f" --output "$h5.tmp" \
            --resolution-preset hllhc_alleta --max-tracks-per-sub 1536 --max-pv 300 \
            --compression lzf --max-events "$H5_MAX_EVENTS" > "$OUT/logs/h5_$(basename "$f" .root).log" 2>&1 \
          && mv "$h5.tmp" "$h5" ) &
        H5_PIDS+=($!)
    done
fi

# 3. entry shards: all entries (or ENTRIES) minus the inspected exclusions
python - "$OUT" "$SHARDS" "${ENTRIES:-}" "${ROOTS[@]}" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
out, shards, sub, roots = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
ins = {f["path"]: f for f in json.loads((out / "inspect.json").read_text())["files"]}
plan = []
for i, r in enumerate(roots):
    f = ins[str(Path(r).resolve())]
    e = np.load(sub).astype(np.int64) if sub else np.arange(f["n_events"], dtype=np.int64)
    bad = np.unique(np.concatenate([np.asarray(v, np.int64) for v in f["excluded_entries"].values()]))
    e = np.setdiff1d(e, bad)
    for j, part in enumerate(np.array_split(e, shards)):
        if len(part):
            d = out / "infer" / f"f{i}_s{j}"
            d.mkdir(parents=True, exist_ok=True)
            p = d.with_suffix(".entries.npy")
            if p.exists() and not np.array_equal(np.load(p), part):
                raise SystemExit(f"{p} exists with other entries; use a new OUT")
            np.save(p, part)
            plan.append(f"{d.name} {r} {p} {len(part)}")
(out / "parts.txt").write_text("\n".join(plan) + "\n")
print(f"{len(plan)} part(s):", *plan, sep="\n  ")
EOF

# 4. inference, one process per part (all on DEVICE)
PIDS=()
while read -r name root entries n; do
    if [[ -f "$OUT/infer/$name/DONE" ]]; then continue; fi
    log "infer $name ($n events) on device $DEVICE"
    python -u -m gnn.evaluation.chain_inference --root "$root" --entries "$entries" \
        --density "$DENSITY" --gnn "v2e527=$GNN_CKPT" -d "$DEVICE" --out "$OUT/infer/$name" \
        >> "$OUT/logs/infer_$name.log" 2>&1 &
    PIDS+=($!)
done < "$OUT/parts.txt"
for p in ${PIDS[@]+"${PIDS[@]}"}; do wait "$p" || { log "inference failed (pid $p), see logs/"; exit 1; }; done
log "inference done"

# 5. chain metrics per part (t = 0 and the frozen t; HS rule >= 2 tracks)
METRICS=()
INFER=()
while read -r name root entries n; do
    m="$OUT/metrics/$name.npz"
    INFER+=("$OUT/infer/$name")
    METRICS+=("$m")
    [[ -f "$m" ]] && continue
    log "metrics $name"
    python -u -m gnn.evaluation.chain_t_metrics --infer "$OUT/infer/$name" --gnn v2e527 \
        --hs-min-tracks 2 --t-grid 0.0 "$T" --workers "$WORKERS" --out "$m" \
        > "$OUT/logs/metrics_$name.log" 2>&1
done < "$OUT/parts.txt"

# 6. summaries, plots, report
log "pre-GNN summary"
python -u scripts/physics_sample_pregnn.py --infer "${INFER[@]}" --label "$LABEL" --out "$OUT/pregnn" 2>&1 | tee "$OUT/logs/pregnn.log"
log "chain summary"
python -u scripts/physics_sample_chain.py --metrics "${METRICS[@]}" --label "$LABEL" --out "$OUT/chain" 2>&1 | tee "$OUT/logs/chain.log"
log "plots"
python -u scripts/physics_sample_plots.py --dir "$OUT" --label "$LABEL" 2>&1 | tee "$OUT/logs/plots.log"
REPORT=(--dir "$OUT" --label "$LABEL")
if [[ -n "${NOTE_PRE:-}" && -n "${NOTE_CHAIN:-}" ]]; then REPORT+=(--note-pre "$NOTE_PRE" --note-chain "$NOTE_CHAIN"); fi
python -u scripts/physics_sample_report.py "${REPORT[@]}" 2>&1 | tee "$OUT/logs/report.log"
for p in ${H5_PIDS[@]+"${H5_PIDS[@]}"}; do wait "$p" || log "h5 conversion failed (pid $p), see logs/h5_*.log"; done
log "done: $OUT/summary.md"
touch "$OUT/DONE"
