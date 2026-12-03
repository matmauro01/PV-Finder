"""Train one EB target variant with the exact s8 recipe on the full s8 data.

Thin wrapper around ``pv_finder.training.train_hllhc_e2e`` (production s8
config, seed 42, 1+1 epochs). Only the targets change:

* data: tracks from the original PU200 HDF5 files, targets from the variant's
  shards (``build_full_targets.py``), with the production split and order;
* model: the histogram length ``n_bins`` (1000, or 2000 for 0.02 mm);
* validation: production for 1000 bins; MSE only for 2000 bins, because the
  efficiency in ``training.validate`` assumes 0.04 mm bins (telemetry only);
* Phase 1 also saves every ``save_every_n_steps`` batches (phase1_saver).

Resume: ``--phase1-checkpoint`` skips Phase 1; ``--resume`` restarts Phase 2
from an epoch checkpoint (production behaviour).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pv_finder.data.h5_dataset import H5Dataset_tracksHists  # noqa: E402
from pv_finder.models.autoencoder_models import MaskedDNN  # noqa: E402
from pv_finder.models.unet_v2 import TracksToHist_v2, UNet_1000_v2  # noqa: E402
from pv_finder.training import hllhc_helpers as H  # noqa: E402
from pv_finder.training import train_hllhc_e2e as T  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase1_saver  # noqa: E402


class TracksToHistN(TracksToHist_v2):
    """``TracksToHist_v2`` with a configurable histogram length."""

    def __init__(self, t2kde: nn.Module, k2h: nn.Module, n_bins: int):
        super().__init__(t2kde, k2h)
        self.n_bins = n_bins

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kde = self.t2kde(x)
        return self.k2h(kde.view(x.shape[0], self.n_latent, self.n_bins))


class FullTargets(Dataset):
    """Position ``i`` -> (tracks of global sub-event ``gidx[i]``, its variant target).

    ``gidx`` is the production split (``perm[:train]`` or the val slice of
    np.random.default_rng(42).permutation over the six-file ConcatDataset), in
    the production order, so with the same seed the batches are the
    production batches. Targets live in LZF shards written by
    ``build_full_targets.py``: file ``f``, local row ``l`` is shard
    ``l // rows_per_shard``, row ``l % rows_per_shard``.
    """

    def __init__(self, files: list[str], gidx: np.ndarray, vdir: Path):
        done = json.loads((vdir / "DONE.json").read_text())
        self.rows_per_shard = 12 * int(done["events_per_shard"])
        self.files = files
        self.names = [Path(p).stem for p in files]
        self.gidx = np.asarray(gidx, dtype=np.int64)
        self.vdir = str(vdir)
        sizes, width = [], 0
        for p in files:
            d = H5Dataset_tracksHists(p)
            sizes.append(len(d))
            width = max(width, d._local_max_tracks)
        self.width = width
        self.offs = np.concatenate([[0], np.cumsum(sizes)])
        if int(self.offs[-1]) != int(done["n_subevents"]):
            raise ValueError("target shards do not cover the training files")
        for name, n_sub in zip(self.names, sizes):
            n_sh = -(-n_sub // self.rows_per_shard)
            for k in range(n_sh):
                if not (vdir / name / f"shard_{k:04d}.h5").exists():
                    raise FileNotFoundError(f"missing shard {name}/{k}")
        self._ds: list | None = None
        self._sh: dict = {}

    def __len__(self) -> int:
        return len(self.gidx)

    def __getstate__(self) -> dict:
        s = self.__dict__.copy()
        s["_ds"], s["_sh"] = None, {}
        return s

    def __getitem__(self, i: int):
        if self._ds is None:
            self._ds = [
                H5Dataset_tracksHists(p, target_max_tracks=self.width)
                for p in self.files
            ]
        g = int(self.gidx[i])
        f = int(np.searchsorted(self.offs, g, side="right") - 1)
        loc = g - int(self.offs[f])
        k, r = divmod(loc, self.rows_per_shard)
        key = (f, k)
        if key not in self._sh:
            self._sh[key] = h5py.File(
                f"{self.vdir}/{self.names[f]}/shard_{k:04d}.h5", "r"
            )["t"]
        tracks = self._ds[f].getTracks(loc)
        return tracks, np.asarray(self._sh[key][r], dtype=np.float32)[None, :]


def make_loaders(configs: dict):
    """Production split and loader settings (collect_data_poca_ATLAS)."""
    vdir = Path(configs["targets_dir"]) / configs["variant"]
    n = int(json.loads((vdir / "DONE.json").read_text())["n_subevents"])
    perm = np.random.default_rng(42).permutation(n)
    split = configs["train_split"]
    n_tr, n_va = int(n * split[0]), int(n * split[1])
    kw = dict(
        batch_size=configs["batch_size"],
        num_workers=configs["num_workers"],
        prefetch_factor=configs.get("prefetch_factor", 4),
        persistent_workers=True,
        pin_memory=True,
    )
    tr = FullTargets(configs["data_file"], perm[:n_tr], vdir)
    va = FullTargets(configs["data_file"], perm[n_tr : n_tr + n_va], vdir)
    print(f"Train Size: {len(tr)}  Val Size: {len(va)}", flush=True)
    # Both shuffled, as in production, so the RNG draws match.
    return DataLoader(tr, shuffle=True, **kw), DataLoader(va, shuffle=True, **kw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config_file", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--phase1-checkpoint", default=None, dest="phase1_checkpoint")
    ap.add_argument(
        "--max-steps", type=int, default=0, help="smoke test: stop after N steps"
    )
    args = ap.parse_args()
    with open(args.config_file) as f:
        configs = yaml.safe_load(f)
    configs["config_file"] = args.config_file
    n_bins = int(configs.get("n_bins", 1000))

    def build_model(cfg: dict, device: torch.device) -> nn.Module:
        mc = cfg["models_config"]
        nl = mc.get("n_latent_channels", 1)
        t2kde = MaskedDNN(input_size=mc["n_input_features"],
                          hidden_nodes=list(mc["l_hidden_nodes"]),
                          output_size=n_bins * nl, leaky_param=0.01, maskVal=-240.0,
                          predScaleFactor=0.001)  # fmt: skip
        k2h = UNet_1000_v2(
            n=mc["n_unet_channels"], n_features=nl, dropout_p=mc["dropout"]
        )
        return TracksToHistN(t2kde, k2h, n_bins).to(device)

    def collect(**_kw):
        tr, va = make_loaders(configs)
        return tr, va, None

    @torch.no_grad()
    def validate_mse(model, loader, loss_fn, device):
        model.eval()
        tot, n = 0.0, 0
        for x, y in loader:
            out = model(x.to(device).float())
            tot += loss_fn(out, y.to(device).float()[:, 0, :]).item()
            n += 1
        model.train()
        return tot / max(n, 1), SimpleNamespace(eff_rate=math.nan, fp_rate=math.nan)

    T.build_model = build_model
    T.collect_data_poca = collect
    if n_bins != 1000:
        # training.validate's efficiency assumes 0.04 mm bins: MSE only here.
        T.validate_phase2_epoch = validate_mse
    phase1_saver.install(T, int(configs["save_every_n_steps"]), configs["save_folder"],
                         configs["runname"])  # fmt: skip

    def forward_mlp_n(model, inputs):
        kde = model.t2kde(inputs)
        return kde.view(kde.shape[0], model.n_latent, model.n_bins)

    H.forward_mlp_v2 = forward_mlp_n  # Phase-1 MLP-only forward at n_bins

    if args.max_steps > 0:
        # Smoke test: cut every epoch after max_steps batches.
        orig_iter = DataLoader.__iter__

        def short_iter(self):
            for k, b in enumerate(orig_iter(self)):
                if k >= args.max_steps:
                    return
                yield b

        DataLoader.__iter__ = short_iter
        DataLoader.__len__ = lambda self: args.max_steps

    T.main(configs, phase1_checkpoint=args.phase1_checkpoint, resume=args.resume)


if __name__ == "__main__":
    main()
