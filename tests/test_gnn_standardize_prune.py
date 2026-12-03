"""Tests for TTVAv3 input standardisation, the input statistics and kNN pruning."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO / "src"))

from gnn.data.graph_construction import create_inference_graph  # noqa: E402
from gnn.data.knn_prune import (  # noqa: E402
    E_KEY,
    REV_KEY,
    _keep_mask_general,
    keep_mask,
    prune_knn,
)
from gnn.models.ttva_v3 import TTVAv3  # noqa: E402
from gnn.training.input_stats import StatsAccumulator, add_graph  # noqa: E402

P2C = dict(arch="ign", hidden=32, layers=3, heads=4, dropout=0.1, norm=True,
           pv_counts=True, pv_sigma=True, loss="softmax_null")  # fmt: skip


def _graph(seed: int, n_t: int = 40, n_p: int = 12, knn: int | None = 8):  # noqa: ANN202
    """A random chain-like inference graph with labels and pv.sigma."""
    rng = np.random.default_rng(seed)
    z0 = rng.normal(0, 50, n_t).astype(np.float32)
    d0 = rng.normal(0, 0.05, n_t).astype(np.float32)
    ez0 = rng.uniform(0.02, 1.0, n_t).astype(np.float32)
    ed0 = rng.uniform(0.01, 0.1, n_t).astype(np.float32)
    x = np.stack([d0, z0, ed0, ez0, rng.normal(0, 0.005, n_t), rng.uniform(0, 3, n_t),
                  rng.uniform(-3, 3, n_t), rng.uniform(0.02, 1, n_t)], 1).astype(np.float32)  # fmt: skip
    pz = np.sort(rng.normal(0, 50, n_p))
    ph = rng.uniform(0.1, 3, n_p).astype(np.float32)
    ps = rng.uniform(0.01, 0.1, n_p).astype(np.float32)
    g = create_inference_graph(z0, d0, ez0, ed0, x, pz, ph, ps, knn=knn)
    g["pv"].sigma = torch.from_numpy(ps)
    ei = g[E_KEY].edge_index
    target = torch.from_numpy(rng.integers(-1, n_p, n_t))
    g[E_KEY].y = (ei[1] == target[ei[0]]).float()
    return g, (z0, d0, ez0, ed0, x, pz, ph, ps)


def _seeded(**kw) -> TTVAv3:  # noqa: ANN003
    torch.manual_seed(0)
    return TTVAv3(**{**P2C, **kw}).eval()


def test_default_path_unchanged() -> None:
    """standardize defaults off: same config, same state-dict keys, same outputs."""
    base = _seeded()
    assert "standardize" not in base.config
    assert not any(k.startswith("in_") for k in base.state_dict())
    std = _seeded(standardize=True)  # identity stats (mean 0, std 1)
    assert std.config["standardize"] is True
    g, _ = _graph(1)
    with torch.no_grad():
        assert torch.equal(base.scores(g), std.scores(g))
        logit, null = base(g)
    # the encoder inputs of the default path are the asinh transform only
    xt, xp, e, _, _ = base._inputs(g)
    assert torch.equal(xt, torch.asinh(g["track"].x / base.s_trk))
    assert torch.equal(e, torch.asinh(g[E_KEY].edge_attr / base.s_edge))
    # a default model loads a state dict without standardisation buffers strictly
    again = TTVAv3(**P2C)
    again.load_state_dict(base.state_dict(), strict=True)
    with torch.no_grad():
        assert torch.equal(again.eval()(g)[0], logit)


def test_standardised_inputs_match_manual() -> None:
    """(raw - mean) / std per feature, raw = asinh(x / s) plus the PV extras."""
    model = _seeded(standardize=True)
    g, _ = _graph(2)
    rng = np.random.default_rng(3)
    stats = {n: (rng.normal(0, 1, d).tolist(), rng.uniform(0.5, 2, d).tolist())
             for n, d in (("t", 8), ("p", 5), ("e", 3))}  # fmt: skip
    model.set_input_stats(stats)
    xt, xp, e, _, _ = model._inputs(g)
    raw_t = torch.asinh(g["track"].x / torch.tensor([0.05, 50.0, 0.05, 0.1, 0.005, 1.0, 1.0, 0.02]))  # fmt: skip
    ls = g[E_KEY].edge_attr[:, 0].abs()
    dst = g[E_KEY].edge_index[1]
    n_p = g["pv"].x.shape[0]
    c1 = torch.zeros(n_p).index_add_(0, dst, (ls < 1).float())
    c3 = torch.zeros(n_p).index_add_(0, dst, (ls < 3).float())
    raw_p = torch.cat([torch.asinh(g["pv"].x / torch.tensor([50.0, 0.1])),
                       torch.log1p(c1)[:, None], torch.log1p(c3)[:, None],
                       torch.asinh(g["pv"].sigma / 0.05)[:, None]], 1)  # fmt: skip
    raw_e = torch.asinh(g[E_KEY].edge_attr / torch.tensor([1.0, 1.0, 0.1]))
    for got, raw, n in ((xt, raw_t, "t"), (xp, raw_p, "p"), (e, raw_e, "e")):
        m, s = (torch.tensor(v) for v in stats[n])
        torch.testing.assert_close(got, (raw - m) / s, rtol=1e-6, atol=1e-6)
    # buffers travel with the state dict
    other = TTVAv3(**P2C, standardize=True)
    other.load_state_dict(model.state_dict())
    assert torch.equal(other.in_std_p, model.in_std_p)


def test_set_input_stats_rejects_bad_input() -> None:
    """Wrong shapes, zero std and models without standardisation are refused."""
    with pytest.raises(RuntimeError):
        _seeded().set_input_stats({})
    m = _seeded(standardize=True)
    ok = {"t": ([0.0] * 8, [1.0] * 8), "p": ([0.0] * 5, [1.0] * 5), "e": ([0.0] * 3, [1.0] * 3)}  # fmt: skip
    with pytest.raises(ValueError):
        m.set_input_stats({**ok, "e": ([0.0] * 2, [1.0] * 2)})
    with pytest.raises(ValueError):
        m.set_input_stats({**ok, "t": ([0.0] * 8, [0.0] * 8)})


def test_input_stats_match_direct_computation() -> None:
    """Accumulated mean/std over graphs equal those of the concatenated inputs."""
    model = _seeded()
    graphs = [_graph(s)[0] for s in (4, 5, 6)]
    acc = StatsAccumulator()
    for g in graphs:
        add_graph(acc, model, g)
    res = acc.result()
    for j, n in enumerate(("t", "p", "e")):
        x = torch.cat([model.raw_inputs(g)[j] for g in graphs]).double()
        torch.testing.assert_close(torch.tensor(res[n][0], dtype=torch.float64), x.mean(0), rtol=1e-9, atol=1e-9)  # fmt: skip
        torch.testing.assert_close(torch.tensor(res[n][1], dtype=torch.float64), x.std(0, unbiased=False), rtol=1e-7, atol=1e-9)  # fmt: skip


@pytest.mark.parametrize("seed", [7, 8, 9])
def test_prune_equals_rebuild(seed: int) -> None:
    """A k = 8 graph pruned to k = 3 equals the k = 3 build, labels included."""
    g, args = _graph(seed)
    p = prune_knn(g, 3)
    r = create_inference_graph(*args, knn=3)
    assert torch.equal(p[E_KEY].edge_index, r[E_KEY].edge_index)
    assert torch.equal(p[E_KEY].edge_attr, r[E_KEY].edge_attr)
    assert torch.equal(p[REV_KEY].edge_index, r[REV_KEY].edge_index)
    assert torch.equal(p[REV_KEY].edge_attr, r[REV_KEY].edge_attr)
    # labels: the kept edges keep their label, pruned positives disappear
    full = {tuple(e): y for e, y in zip(g[E_KEY].edge_index.T.tolist(), g[E_KEY].y.tolist())}  # fmt: skip
    assert [full[tuple(e)] for e in p[E_KEY].edge_index.T.tolist()] == p[
        E_KEY
    ].y.tolist()
    assert float(p[E_KEY].y.sum()) <= float(g[E_KEY].y.sum())
    assert torch.equal(p["pv"].x, g["pv"].x) and torch.equal(p["track"].x, g["track"].x)


def test_prune_small_graph_and_general_path() -> None:
    """Fewer candidates than k: unchanged; the general sort agrees with the fast path."""
    g, _ = _graph(10, n_p=4, knn=None)  # fully connected, 4 edges per track
    assert prune_knn(g, 6) is g
    g, _ = _graph(11)
    src, dz = g[E_KEY].edge_index[0], g[E_KEY].edge_attr[:, 2]
    assert torch.equal(keep_mask(src, dz, 3), _keep_mask_general(src, dz, 3))
    # shuffled edge order uses the general path; same edges kept
    perm = torch.randperm(len(src), generator=torch.Generator().manual_seed(0))
    m = keep_mask(src[perm], dz[perm], 3)
    assert torch.equal(m, keep_mask(src, dz, 3)[perm])
