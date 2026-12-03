"""EB G7/G20 (meeting item 8): truth vertices sharing one peak, all called merged.

Current rule (note Sec. 2, Fig. 2.6b): the truth vertex won in the one-to-one
step is clean, the ones claimed later by the same peak are merged. Alternative:
every truth vertex of a merged peak is merged. Guglielmo's criterion: call the
primary merged only if a partner is resolvable, i.e. farther from it than the
experimental resolution. Pre-GNN, 0.17 mm window, PU200, PV-Finder (s8) and
AMVF on the same events.

    PYTHONPATH=src python -u scripts/eb_quick/item6_merged_counting.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from eb_lib import (
    AMVF_C,
    CLEAN,
    FAKE,
    MERGED,
    OUT,
    PU200_DESC,
    PVF_C,
    REPO,
    SPLIT,
    T_CLEAN,
    T_MERGED,
    T_MISSED,
    boot_ratio,
    boot_weights,
    classify,
    desc,
    load,
    save_figure,
    seg,
    sigma_model,
    use_atlas_style,
)

SIGMA_VV = 0.217  # PV-Finder sigma_vtx-vtx at PU200 [mm]
# resolvability thresholds: name -> function(dz, s_pair) -> bool
CRITERIA = {
    "dz > 1 sigma_pair": lambda dz, s: dz > s,
    "dz > 2 sigma_pair": lambda dz, s: dz > 2 * s,
    "dz > 3 sigma_pair": lambda dz, s: dz > 3 * s,
    "dz > 0.1694 mm": lambda dz, s: dz > 0.1694,
    "dz > 0.217 mm (sigma_vtx-vtx)": lambda dz, s: dz > SIGMA_VV,
}
HEADLINE = "dz > 1 sigma_pair"


def run(tag: str) -> tuple[dict, dict]:
    """Per-event counts and the shared-pair separations for both algorithms."""
    d = load(tag)
    n_ev = len(d["event_idx"])
    res, pairs = {}, {}
    for alg in ("pvf", "amvf"):
        cnt = np.zeros((n_ev, 13))
        dzs, spairs = [], []
        res_k: dict[str, list[int]] = {k: [] for k in CRITERIA}
        for i in range(n_ev):
            tz_all = seg(d["truth_z"], d["truth_off"], i)
            tn_all = seg(d["truth_ntrk"], d["truth_off"], i)
            sel = tn_all >= 2
            tz, tn = tz_all[sel], tn_all[sel]
            rz = seg(d[f"{alg}_z"], d[f"{alg}_off"], i)
            rc, tc, owner, prim = classify(tz, rz)
            # alternative: the primary of a merged peak becomes merged
            shared_prim = np.zeros(len(tz), bool)
            resolvable = {k: np.zeros(len(tz), bool) for k in CRITERIA}
            for r in np.flatnonzero(rc == MERGED):
                p = prim[r]
                shared_prim[p] = True
                for j in np.flatnonzero((owner == r) & (tc == T_MERGED)):
                    dz = abs(float(tz[j]) - float(tz[p]))
                    s = float(np.hypot(sigma_model(tn[p]), sigma_model(tn[j])))
                    dzs.append(dz)
                    spairs.append(s)
                    for k, f in CRITERIA.items():
                        resolvable[k][p] |= f(dz, s)
            cnt[i, :7] = [len(tz), (tc == T_CLEAN).sum(), (tc == T_MERGED).sum(), (tc == T_MISSED).sum(), shared_prim.sum(), (rc == CLEAN).sum(), (rc == MERGED).sum()]  # fmt: skip
            cnt[i, 7:9] = [(rc == SPLIT).sum(), (rc == FAKE).sum()]
            cnt[i, 9] = len(rz)
            cnt[i, 10] = resolvable[HEADLINE].sum()
            cnt[i, 11] = resolvable["dz > 0.1694 mm"].sum()
            cnt[i, 12] = resolvable["dz > 3 sigma_pair"].sum()
            for k in CRITERIA:
                res_k[k].append(resolvable[k].sum())
        res[alg] = {
            "cnt": cnt,
            "resolvable": {k: np.asarray(v) for k, v in res_k.items()},
        }
        pairs[alg] = (np.asarray(dzs), np.asarray(spairs))
    return res, pairs


def summarise(tag: str, res: dict, pairs: dict) -> dict:
    """Totals, efficiencies and bootstrap errors (paired between algorithms)."""
    n_ev = len(res["pvf"]["cnt"])
    w = boot_weights(n_ev, 2000, 20261202)
    out: dict = {"n_events": n_ev}
    for alg in ("pvf", "amvf"):
        c = res[alg]["cnt"]
        nt = c[:, 0]
        tot = c.sum(0)
        o: dict = {
            "n_truth": int(tot[0]),
            "truth_current": {
                "clean": int(tot[1]),
                "merged": int(tot[2]),
                "missed": int(tot[3]),
            },  # fmt: skip
            "truth_all_merged": {
                "clean": int(tot[1] - tot[4]),
                "merged": int(tot[2] + tot[4]),
                "missed": int(tot[3]),
            },  # fmt: skip
            "clean_to_merged": int(tot[4]),
            "reco": {
                "clean": int(tot[5]),
                "merged": int(tot[6]),
                "split": int(tot[7]),
                "fake": int(tot[8]),
                "total": int(tot[9]),
            },  # fmt: skip
        }
        for key, num in (
            ("eff_inclusive", c[:, 1] + c[:, 2]),
            ("eff_one_to_one", c[:, 1]),
            ("clean_fraction_all_merged", c[:, 1] - c[:, 4]),
            ("clean_fraction_guglielmo_1sigma", c[:, 1] - c[:, 10]),
            ("clean_fraction_guglielmo_0p1694", c[:, 1] - c[:, 11]),
            ("clean_fraction_guglielmo_3sigma", c[:, 1] - c[:, 12]),
        ):
            v, e = boot_ratio(num, nt, w)
            o[key] = {"value": float(v[0]), "err": float(e[0])}
        dz, s = pairs[alg]
        o["shared_pairs"] = {
            "n_pairs": int(len(dz)),
            "median_dz_mm": float(np.median(dz)) if len(dz) else None,
            "median_sigma_pair_mm": float(np.median(s)) if len(s) else None,
        }
        o["resolvable_primaries"] = {}
        for k, f in CRITERIA.items():
            n_pr = int(res[alg]["resolvable"][k].sum())
            o["resolvable_primaries"][k] = {
                "primaries": n_pr,
                "frac_of_shared_primaries": n_pr / max(int(tot[4]), 1),
                "pairs": int(f(dz, s).sum()),
                "frac_of_pairs": float(f(dz, s).mean()) if len(dz) else None,
            }
        out[alg] = o
    # paired differences PVF - AMVF (same events, same replicas)
    cp, ca = res["pvf"]["cnt"], res["amvf"]["cnt"]
    diffs = {}
    for key, fp, fa in (
        ("eff_inclusive", cp[:, 1] + cp[:, 2], ca[:, 1] + ca[:, 2]),
        ("eff_one_to_one", cp[:, 1], ca[:, 1]),
        ("clean_fraction_all_merged", cp[:, 1] - cp[:, 4], ca[:, 1] - ca[:, 4]),
        ("clean_fraction_guglielmo_1sigma", cp[:, 1] - cp[:, 10], ca[:, 1] - ca[:, 10]),
    ):
        vals = (w @ fp.astype(float) - w @ fa.astype(float)) / (w @ cp[:, 0].astype(float))  # fmt: skip
        diffs[key] = {"value": float((fp.sum() - fa.sum()) / cp[:, 0].sum()), "err": float(vals.std(ddof=1))}  # fmt: skip
    out["pvf_minus_amvf"] = diffs
    return out


def plot(tag: str, pairs: dict, summ: dict) -> list[str]:
    """Separation of the truth vertices sharing a peak, in mm and in sigma_pair."""
    use_atlas_style()
    names = []
    for unit in ("mm", "sigma"):
        fig, ax = plt.subplots(figsize=(8, 6))
        bins = np.linspace(0, 0.34, 35) if unit == "mm" else np.linspace(0, 8, 41)
        for alg, col, lab in (("pvf", PVF_C, "PV-Finder"), ("amvf", AMVF_C, "AMVF")):
            dz, s = pairs[alg]
            x = dz if unit == "mm" else dz / s
            ax.hist(x, bins=bins, histtype="step", lw=2, color=col, label=f"{lab} ({len(dz):,} pairs)".replace(",", " "))  # fmt: skip
        if unit == "mm":
            ax.axvline(
                0.1694, ymax=0.68, color="0.3", ls="--", lw=1.2, label="0.1694 mm"
            )
            ax.axvline(SIGMA_VV, ymax=0.68, color="0.3", ls=":", lw=1.2, label=r"$\sigma_{vtx-vtx}$ = 0.217 mm")  # fmt: skip
            ax.set_xlabel(
                r"$|z_{T_2} - z_{T_1}|$ of truth vertices sharing a peak [mm]"
            )
        else:
            for k, ls in ((1, "--"), (3, ":")):
                ax.axvline(
                    k,
                    ymax=0.68,
                    color="0.3",
                    ls=ls,
                    lw=1.2,
                    label=rf"{k} $\sigma_{{pair}}$",
                )
            ax.set_xlabel(
                r"$|z_{T_2} - z_{T_1}| / \sqrt{\sigma(n_1)^2 + \sigma(n_2)^2}$"
            )
        ax.set_ylabel("Truth-vertex pairs")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
        desc(ax, PU200_DESC + f" ({summ['n_events']:,} events), {tag}".replace(",", " "), "0.17 mm window, before the GNN")  # fmt: skip
        ax.legend(loc="upper right", fontsize="small", frameon=False)
        name = f"item6_shared_pair_dz_{unit}_{tag}"
        save_figure(fig, OUT / "item6", name)
        names.append(name)
    # truth labels, current vs all-merged vs Guglielmo
    fig, ax = plt.subplots(figsize=(8, 6))
    rules = [("Current", "eff_one_to_one"), ("All merged", "clean_fraction_all_merged"), ("Merged if\n" + r"$\Delta z > \sigma_{pair}$", "clean_fraction_guglielmo_1sigma"), ("Merged if\n" + r"$\Delta z > 0.1694$ mm", "clean_fraction_guglielmo_0p1694")]  # fmt: skip
    x = np.arange(len(rules))
    for k, (alg, col, lab) in enumerate(
        (("pvf", PVF_C, "PV-Finder"), ("amvf", AMVF_C, "AMVF"))
    ):
        o = summ[alg]
        clean = np.array([o[key]["value"] for _, key in rules]) * 100
        found = o["eff_inclusive"]["value"] * 100
        ax.bar(
            x + (k - 0.5) * 0.38, clean, 0.36, color=col, label=f"{lab}: clean truth"
        )
        ax.bar(x + (k - 0.5) * 0.38, found - clean, 0.36, bottom=clean, color=col, alpha=0.35, label=f"{lab}: merged truth")  # fmt: skip
    ax.set_xticks(x)
    ax.set_xticklabels([r for r, _ in rules], fontsize="small")
    ax.set_ylabel("Fraction of truth vertices [%]")
    ax.set_ylim(0, 125)
    desc(ax, PU200_DESC + f", {tag}, 0.17 mm window, before the GNN", "clean + merged = Eq. (1) efficiency")  # fmt: skip
    ax.legend(loc="upper right", fontsize="x-small", frameon=False, ncol=2)
    name = f"item6_truth_labels_{tag}"
    save_figure(fig, OUT / "item6", name)
    names.append(name)
    return names


def main() -> None:
    result: dict = {}
    for tag in ("r16443", "r16638"):
        res, pairs = run(tag)
        s = summarise(tag, res, pairs)
        s["plots"] = plot(tag, pairs, s) if tag == "r16443" else []
        result[tag] = s
        print(tag, json.dumps(s, indent=1), flush=True)
    # cross-check against the saved Table 4.1 numbers (r16443)
    ref = json.load(open(REPO / "outputs/11_12_2026_output/hllhc_final/h1_vertex_finding/compare_r16443/compare.json"))  # fmt: skip
    chk = {}
    for alg, arm in (("pvf", "s8@common"), ("amvf", "AMVF")):
        o, a = result["r16443"][alg], ref["arms"][arm]
        chk[alg] = {
            "n_found": [
                o["truth_current"]["clean"] + o["truth_current"]["merged"],
                int(a["n_found"]),
            ],  # fmt: skip
            "n_fake": [o["reco"]["fake"], int(a["n_fake"])],
            "n_split": [o["reco"]["split"], int(a["n_split"])],
            "n_reco": [o["reco"]["total"], int(a["n_reco"])],
        }
    result["check_vs_compare_json"] = chk
    print(json.dumps(chk), flush=True)
    with open(OUT / "item6" / "item6_summary.json", "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
