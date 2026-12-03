"""Prune kNN TTVA graphs to fewer candidates per track.

``graph_construction.create_inference_graph`` connects each track to its k
nearest candidates in |z0 - z_PV| and orders a track's edges by candidate
index. ``prune_knn(g, k)`` keeps, per track, the k edges with the smallest
|dz| (edge_attr column 2) and keeps the original edge order, so a k = 20
graph pruned to k = 6 is the k = 6 build of the same event (ties in |dz| go to
the lower candidate index; ``scripts/gnn_retrain_eb_prune_check.py`` checks it
against real rebuilds). Every edge-level attribute (``y`` included) is pruned
with the edges, so a track whose positive edge is dropped has no positive
edge, as in a real k = 6 build. The reverse relation written by
``ToUndirected`` is rebuilt from the pruned forward edges. Node and graph
attributes are untouched (the PV count features of ``TTVAv3`` are computed
from the edges in the model and follow automatically).

Pre-pruning shards to disk (the training then reads the small files; its
``knn_prune`` is a no-op on them):

    PYTHONPATH=src python -u -m gnn.data.knn_prune -k 6 --out-dir <dir> <shard.pt> ...
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch_geometric.data import HeteroData

E_KEY = ("track", "to", "pv")
REV_KEY = ("pv", "rev_to", "track")
DZ_COL = 2


def keep_mask(src: torch.Tensor, dz: torch.Tensor, k: int) -> torch.Tensor:
    """Boolean mask of the k smallest-|dz| edges of each source track.

    Ties in |dz| keep the earlier edge (lower candidate index in builder order).
    Builder graphs (track-major, the same number of edges per track) take a
    reshaped fast path; any other edge layout uses the general sort.
    """
    n_e, dev = src.numel(), src.device
    if n_e == 0:
        return torch.zeros(0, dtype=torch.bool, device=dev)
    n_t = int(src.max()) + 1
    m = n_e // n_t
    if m * n_t == n_e and torch.equal(src, torch.arange(n_t, device=dev).repeat_interleave(m)):  # fmt: skip
        if m <= k:
            return torch.ones(n_e, dtype=torch.bool, device=dev)
        order = torch.argsort(dz.view(n_t, m), dim=1, stable=True)[:, :k]
        mask = torch.zeros(n_t, m, dtype=torch.bool, device=dev)
        mask.scatter_(1, order, True)
        return mask.view(-1)
    return _keep_mask_general(src, dz, k)


def _keep_mask_general(src: torch.Tensor, dz: torch.Tensor, k: int) -> torch.Tensor:
    """``keep_mask`` for any edge order (stable sorts by dz, then by src)."""
    n_e, dev = src.numel(), src.device
    pos = torch.arange(n_e, device=dev)
    order = torch.argsort(dz, stable=True)
    order = order[torch.argsort(src[order], stable=True)]
    s_src = src[order]
    first = torch.ones(n_e, dtype=torch.bool, device=dev)
    first[1:] = s_src[1:] != s_src[:-1]
    start = torch.cummax(torch.where(first, pos, torch.zeros_like(pos)), 0).values
    mask = torch.zeros(n_e, dtype=torch.bool, device=dev)
    mask[order[(pos - start) < k]] = True
    return mask


def prune_knn(g: HeteroData, k: int) -> HeteroData:
    """``g`` with at most k candidate edges per track (see module doc).

    Returns a pruned copy, or ``g`` itself when nothing is pruned.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    store = g[E_KEY]
    ei = store.edge_index
    n_e = ei.shape[1]
    if REV_KEY in g.edge_types:
        rev = g[REV_KEY].edge_index
        if not torch.equal(rev, ei.flip(0)):
            raise ValueError("reverse edges are not the flipped forward edges")
    mask = keep_mask(ei[0], store.edge_attr[:, DZ_COL], k)
    if bool(mask.all()):
        return g  # already at most k edges per track
    out = g.clone()
    for key, val in store.items():
        if torch.is_tensor(val):
            if key == "edge_index":
                out[E_KEY][key] = val[:, mask]
            elif val.dim() >= 1 and val.shape[0] == n_e:
                out[E_KEY][key] = val[mask]
    if REV_KEY in g.edge_types:
        for key, val in g[REV_KEY].items():
            if torch.is_tensor(val):
                if key == "edge_index":
                    out[REV_KEY][key] = out[E_KEY].edge_index.flip(0)
                elif val.dim() >= 1 and val.shape[0] == n_e:
                    out[REV_KEY][key] = val[mask]
    return out


def prune_graphs(graphs: list[HeteroData], k: int | None) -> list[HeteroData]:
    """``prune_knn`` on every graph (identity for k None)."""
    if k is None:
        return graphs
    return [prune_knn(g, k) for g in graphs]


def main() -> None:
    """CLI: prune shard files to k candidates per track (one output per input)."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("shards", nargs="+", type=Path)
    ap.add_argument("-k", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    torch.set_num_threads(2)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for path in a.shards:
        out = a.out_dir / path.name
        if out.exists():
            continue
        t0 = time.monotonic()
        graphs = torch.load(path, weights_only=False)
        n_e = sum(int(g[E_KEY].edge_index.shape[1]) for g in graphs)
        n_pos = sum(float(g[E_KEY].y.sum()) for g in graphs)
        graphs = prune_graphs(graphs, a.k)
        stats = {
            "source": str(path.resolve()), "k": a.k, "n_graphs": len(graphs),
            "edges_in": n_e, "edges_out": sum(int(g[E_KEY].edge_index.shape[1]) for g in graphs),
            "positive_in": n_pos, "positive_out": sum(float(g[E_KEY].y.sum()) for g in graphs),
        }  # fmt: skip
        tmp = out.with_suffix(".tmp")
        torch.save(graphs, tmp)
        tmp.replace(out)
        out.with_suffix(".json").write_text(json.dumps(stats, indent=1) + "\n")
        print(f"{path.name}: {stats} ({time.monotonic() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
