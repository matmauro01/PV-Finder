"""Production s8 retrained with another seed (EB studies, Dec 2026).

Exact production recipe and data (``config_hllhc_alleta_v6_small_s8.yml``
copied to configs/eb_studies/eb_s8_seed<k>.yml with new names and folders);
only the seed passed to ``set_seed`` changes. The train/val split keeps its
own fixed rng(42), so the events are the same as production. It measures the
training-to-training spread for the target-width comparison.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))
import phase1_saver  # noqa: E402

from pv_finder.training import train_hllhc_e2e as T  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config_file", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--phase1-checkpoint", default=None, dest="phase1_checkpoint")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    with open(args.config_file) as f:
        configs = yaml.safe_load(f)
    configs["config_file"] = args.config_file
    orig_seed = T.set_seed
    T.set_seed = lambda: orig_seed(args.seed)
    phase1_saver.install(T, int(configs["save_every_n_steps"]), configs["save_folder"],
                         configs["runname"])  # fmt: skip
    print(f"seed = {args.seed}", flush=True)
    T.main(configs, phase1_checkpoint=args.phase1_checkpoint, resume=args.resume)
