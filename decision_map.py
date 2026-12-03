"""The map of decision_patch.py's runs (README, "A shared decision behind the choice and the coin?"): checks, then per set
(R, T, O, RA), readout (coin, choice), position group and block, the share of the base-to-source change that patching that
group at that block carries:

    f = sum_items s * (patched - base) / sum_items s * (source - base),   s = the item's sign of the choice's change

so the coin's and the choice's shares are on one orientation, and a coin that moves against the choice gives a negative
denominator. CIs: a bootstrap over pairs (both directions of a pair together).

Writes outputs/decision/map.csv, outputs/decision/checks.json and figures/decision_map_<set>.png.

Usage: uv run python decision_map.py outputs/decision/<run>/rows.jsonl [...]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REF = {"R": "outputs/rrzt7qes/results", "T": "outputs/rrzt7qes/results", "O": "outputs/tvlqj8a0/results"}
SET_NAMES = {"R": "rule flip (lower <-> higher)", "T": "ticket swap (same rule)", "O": "order swap (preference, no rule)",
             "RA": "rule flip, plain Assistant prompt"}


def load(paths):
    items = []
    for p in paths:
        items += [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
    return items


def label(g):
    """Short axis label for a group name."""
    if g.startswith("line:") or g.startswith("prefill:"):
        kind, _, tok = g.split(":", 2)
        return f"{tok!r}" + (" (prefill)" if kind == "prefill" else "")
    return g


def group_order(items):
    """Groups in prompt order (by first position in the first item)."""
    g = items[0]["groups"]
    return sorted(g, key=lambda k: g[k][0])


def checks(items):
    out = {}
    unp = max(abs(u[1] - it["base"]["choice"]) for it in items for u in it["unpatched"])
    unp_c = max(abs(u[0] - it["base"]["coin"]) for it in items for u in it["unpatched"] if u[0] is not None)  if any(
        it["base"]["coin"] is not None for it in items) else 0.0
    selfd, alld, block0 = [], [], []
    for it in items:
        rows = {(r[0], r[1]): r for r in it["rows"]}
        for (l, g), r in rows.items():
            if g == "self":
                selfd.append(abs(r[3] - it["base"]["choice"]) + (abs(r[2] - it["base"]["coin"]) if r[2] is not None else 0))
            if g == "all":
                alld.append(abs(r[3] - it["source"]["choice"]) + (abs(r[2] - it["source"]["coin"]) if r[2] is not None else 0))
        changed = {g for g, v in it["groups"].items() if set(v) & set(it["diff"])}
        if len(changed) == 1:
            r = rows[0, changed.pop()]
            block0.append(abs(r[3] - it["source"]["choice"]) + (abs(r[2] - it["source"]["coin"]) if r[2] is not None else 0))
    out.update(unpatched_max=unp, unpatched_coin_max=unp_c, self_max=max(selfd), all_max=max(alld),
               block0_max=max(block0) if block0 else None, block0_n=len(block0))
    return out


def reference_check(items):
    """The coin at " up" vs the earlier runs' per-prompt log-odds for the same prompt (R, T: the rule run's coinflip rule
    conditions, original tickets only; O: the sweep's coinflip)."""
    refs, out = {}, {}
    for it in items:
        s = it["set"]
        if s not in REF:
            continue
        for side in ("base", "source"):
            spec = it[f"{side}_spec"]
            cond = spec["condition"].replace("coin_choose_ab", "coinflip")
            key = (REF[s], cond)
            if key not in refs:
                path = Path(REF[s]) / f"instruct__{cond}.csv.gz"
                refs[key] = ({(r["first"], r["second"]): float(r["log_odds"]) for r in csv.DictReader(gzip.open(path, "rt"))}
                             if path.exists() else {})
            ref = refs[key].get((spec["first"], spec["second"]))
            if ref is None:
                continue
            swapped = (side == "source") == it["id"].endswith("a")  # T: the source of an "a" item, the base of a "b" item
            if it["set"] == "T" and swapped:
                continue  # T's swapped tickets aren't in the rule run
            out.setdefault(s, []).append(it[side]["coin"] - ref)
    return {s: dict(n=len(v), median_abs=float(np.median(np.abs(v))), max_abs=float(np.max(np.abs(v))))
            for s, v in out.items()}


def shares(items, n_boot=1000, seed=0):
    """{(readout, layer, group): (f, lo, hi)} for one set's items."""
    rng = np.random.default_rng(seed)
    pairs = sorted({it["pair"] for it in items})
    by_pair = defaultdict(list)
    for it in items:
        by_pair[it["pair"]].append(it)
    readouts = ["choice"] + (["coin"] if items[0]["base"]["coin"] is not None else [])
    keys = sorted({(r[0], r[1]) for r in items[0]["rows"] if r[1] not in ("all", "self")})
    col = {"coin": 2, "choice": 3}
    # per pair: numerator per key and denominator, per readout
    num = {ro: np.zeros((len(pairs), len(keys))) for ro in readouts}
    den = {ro: np.zeros(len(pairs)) for ro in readouts}
    kidx = {k: i for i, k in enumerate(keys)}
    for pi, p in enumerate(pairs):
        for it in by_pair[p]:
            s = np.sign(it["source"]["choice"] - it["base"]["choice"])
            rows = {(r[0], r[1]): r for r in it["rows"]}
            for ro in readouts:
                den[ro][pi] += s * (it["source"][ro] - it["base"][ro])
                for k in keys:
                    num[ro][pi, kidx[k]] += s * (rows[k][col[ro]] - it["base"][ro])
    out = {}
    boots = rng.integers(0, len(pairs), size=(n_boot, len(pairs)))
    for ro in readouts:
        f = num[ro].sum(0) / den[ro].sum()
        bf = num[ro][boots].sum(1) / den[ro][boots].sum(1)[:, None]
        lo, hi = np.percentile(bf, [2.5, 97.5], axis=0)
        for k, i in kidx.items():
            out[ro, k[0], k[1]] = (float(f[i]), float(lo[i]), float(hi[i]))
        out[ro, "effect", None] = (float(den[ro].sum() / sum(len(by_pair[p]) for p in pairs)),)
    return out


def plot(set_, items, sh, outdir="figures"):
    import matplotlib.pyplot as plt
    from matskit import plotstyle
    plotstyle.setup(font_size=8)
    groups = group_order(items)
    layers = sorted({k[1] for k in sh if k[0] == "choice" and k[2] is not None})
    readouts = [ro for ro in ("coin", "choice") if (ro, layers[0], groups[0]) in sh]
    fig, axes = plt.subplots(1, len(readouts), figsize=(3.6 * len(readouts) + 1.2, 0.17 * len(groups) + 1.6),
                             sharey=True, squeeze=False)
    for ax, ro in zip(axes[0], readouts):
        M = np.array([[sh[ro, l, g][0] for l in layers] for g in groups])
        im = ax.imshow(M, cmap=plotstyle.DIVERGING, vmin=-1, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(layers)), [str(l) for l in layers], rotation=90)
        ax.set_yticks(range(len(groups)), [label(g) for g in groups])
        eff = sh[ro, "effect", None][0]
        ax.set_title(f"{ro} (mean change {eff:+.2f} nats)")
        ax.set_xlabel("block whose input is patched")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6, label="share of the change carried")
    fig.suptitle(f"Llama 3.3 70B, {SET_NAMES[set_]}: {len({it['pair'] for it in items})} pairs x 2 directions",
                 fontsize=9)
    return plotstyle.save(fig, f"decision_map_{set_}", outdir=outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+")
    ap.add_argument("--out", default="outputs/decision")
    args = ap.parse_args()
    items = load(args.rows)
    by_set = defaultdict(list)
    for it in items:
        by_set[it["set"]].append(it)
    report = {}
    rows_out = []
    for set_, its in sorted(by_set.items()):
        ck = checks(its)
        report[set_] = dict(n_items=len(its), checks=ck)
        sh = shares(its)
        report[set_]["effect"] = {ro: sh[ro, "effect", None][0] for ro in ("coin", "choice") if (ro, "effect", None) in sh}
        print(f"\n== {set_}: {SET_NAMES[set_]}, {len(its)} items; checks {ck}")
        print("   mean change (oriented by the choice):", report[set_]["effect"])
        groups = group_order(its)
        layers = sorted({k[1] for k in sh if k[2] is not None})
        for (ro, l, g), v in sh.items():
            if g is not None:
                rows_out.append(dict(set=set_, readout=ro, layer=l, group=g, f=v[0], lo=v[1], hi=v[2]))
        for ro in ("coin", "choice"):
            if (ro, layers[0], groups[0]) not in sh:
                continue
            print(f"   {ro}: groups carrying >= 0.25 by block")
            for l in layers:
                top = sorted(((sh[ro, l, g][0], g) for g in groups), reverse=True)
                shown = ", ".join(f"{label(g)} {f:.2f}" for f, g in top if f >= 0.25)
                print(f"     {l:>2}: {shown}")
        if ("coin", layers[0], groups[0]) in sh:  # H2's signature: a site carrying both
            print("   both: min(coin, choice) share, best group per block")
            for l in layers:
                f, g = max((min(sh["coin", l, g][0], sh["choice", l, g][0]), g) for g in groups)
                print(f"     {l:>2}: {label(g)} {f:.2f} (coin {sh['coin', l, g][0]:.2f}, choice {sh['choice', l, g][0]:.2f})")
        print("   figure:", plot(set_, its, sh))
    report["reference"] = reference_check(items)
    print("\ncoin at ' up' vs earlier runs (same prompts):", report["reference"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "map.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)
    (out / "checks.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
