"""Per-feature mean and std of the TTVAv3 encoder inputs on training graphs.

The statistics feed ``TTVAv3.set_input_stats`` (``standardize: true``). They
are taken over every track, PV node and edge of the chosen training shards,
on the inputs exactly as the model sees them before standardisation
(``TTVAv3.raw_inputs``: asinh with the fixed scales, plus the PV count and
sigma extras), after the same kNN pruning as the training run. Only training
shards (the config's ``data_files``) are read, never the validation/monitor
file. std uses the population formula over all elements, accumulated in
float64.

    PYTHONPATH=src python -u -m gnn.training.input_stats \\
        -c configs/gnn/config_gnn_ttva_v3_p2c_std.yml --every 5 --out <stats.json>
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch_geometric.data import HeteroData

from gnn.data.knn_prune import prune_knn
from gnn.models.ttva_v3 import TTVAv3

NAMES = ("t", "p", "e")


class StatsAccumulator:
    """Running float64 sums of x and x^2 per feature for t / p / e inputs."""

    def __init__(self) -> None:
        self.n = dict.fromkeys(NAMES, 0)
        self.s1: dict[str, torch.Tensor | None] = dict.fromkeys(NAMES)
        self.s2: dict[str, torch.Tensor | None] = dict.fromkeys(NAMES)

    def add(self, name: str, x: torch.Tensor) -> None:
        """Add the rows of a (N, F) tensor."""
        x = x.double()
        s1, s2 = x.sum(0), (x * x).sum(0)
        if self.s1[name] is None:
            self.s1[name], self.s2[name] = s1, s2
        else:
            self.s1[name] += s1
            self.s2[name] += s2
        self.n[name] += x.shape[0]

    def result(self) -> dict[str, tuple[list[float], list[float]]]:
        """{name: (mean, std)}; std floored at 1e-6."""
        out = {}
        for name in NAMES:
            if not self.n[name]:
                raise ValueError(f"no '{name}' rows accumulated")
            mean = self.s1[name] / self.n[name]
            var = (self.s2[name] / self.n[name] - mean * mean).clamp(min=0.0)
            out[name] = (mean.tolist(), var.sqrt().clamp(min=1e-6).tolist())
        return out


def add_graph(acc: StatsAccumulator, model: TTVAv3, g: HeteroData) -> None:
    """Accumulate the raw encoder inputs of one graph."""
    with torch.no_grad():
        xt, xp, e, _, _ = model.raw_inputs(g)
    acc.add("t", xt)
    acc.add("p", xp)
    acc.add("e", e)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-c", "--config", required=True, type=Path)
    ap.add_argument("--every", type=int, default=1, help="use every n-th training shard")  # fmt: skip
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    torch.set_num_threads(2)
    cfg = yaml.safe_load(a.config.read_text())
    mc = dict(cfg["model_config"])
    if not mc.get("standardize"):
        raise ValueError("config does not set model_config.standardize")
    model = TTVAv3(**{**mc, "standardize": False}).eval()
    k = cfg.get("knn_prune")
    shards = [Path(p) for p in cfg["data_files"]][:: a.every]
    acc = StatsAccumulator()
    n_graphs = 0
    t0 = time.monotonic()
    for i, path in enumerate(shards):
        for g in torch.load(path, weights_only=False):
            add_graph(acc, model, prune_knn(g, k) if k else g)
            n_graphs += 1
        print(f"{i + 1}/{len(shards)} shards ({path.name}), {n_graphs} graphs, "
              f"{time.monotonic() - t0:.0f} s", flush=True)  # fmt: skip
    res = acc.result()
    rec = {
        "config": str(a.config), "knn_prune": k, "shards": [str(p) for p in shards],
        "n_graphs": n_graphs, "n_rows": acc.n, "model_config": mc,
        "stats": {n: {"mean": m, "std": s} for n, (m, s) in res.items()},
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec["stats"]), flush=True)


def load_stats(path: str | Path) -> dict[str, tuple[list, list]]:
    """Stats JSON written by ``main`` -> the dict ``TTVAv3.set_input_stats`` takes."""
    rec = json.loads(Path(path).read_text())
    return {n: (rec["stats"][n]["mean"], rec["stats"][n]["std"]) for n in NAMES}


if __name__ == "__main__":
    main()
