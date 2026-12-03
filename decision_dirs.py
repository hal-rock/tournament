"""Step 2b's analysis (README, "Step 2b: comparison or decision, causally, at ticket B"): from decision_patch.py dirs rows,
per set (R, T), readout and block, the share of the base-to-source change carried by the full patch at ticket B and by each
1-D interchange (f as in decision_map.py, pair-bootstrap CIs), and for steering the mean change of each readout, split by the
base prompt's rule (pair-bootstrap CIs). Writes outputs/decision/dirs.csv and figures/decision_dirs.png.

Usage: uv run python decision_dirs.py outputs/decision/<run>-dirs/rows.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["full", "x:cmp", "x:dec", "x:rule", "x:rand0", "x:rand1"]
STEER = ["s:cmp:-2", "s:cmp:+2", "s:dec:-2", "s:dec:+2"]


def boot(by_pair, stat, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = sorted(by_pair)
    est = stat([it for k in keys for it in by_pair[k]])
    bs = []
    for _ in range(n):
        ks = rng.choice(keys, len(keys))
        bs.append(stat([it for k in ks for it in by_pair[k]]))
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return est, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    args = ap.parse_args()
    items = [json.loads(x) for x in Path(args.rows).read_text().splitlines() if x.strip()]
    for it in items:
        it["r"] = {(r[0], r[1]): r for r in it["rows"]}
        it["s"] = np.sign(it["source"]["choice"] - it["base"]["choice"])
    unp = max(abs(u[1] - it["base"]["choice"]) for it in items for u in it["unpatched"])
    print(f"{len(items)} items; unpatched rows vs the capture's base: max |diff| {unp}")
    blocks = sorted({r[0] for it in items for r in it["rows"]})
    out = []
    for set_ in ("T", "R"):
        its = [it for it in items if it["set"] == set_]
        by_pair = defaultdict(list)
        for it in its:
            by_pair[it["pair"]].append(it)
        print(f"\n== {set_}: shares of the change (f, 95% CI)")
        for ro, col in (("coin", 2), ("choice", 3)):
            den = lambda xs: sum(x["s"] * (x["source"][ro] - x["base"][ro]) for x in xs)
            for b in blocks:
                cells = []
                for arm in ARMS:
                    f, lo, hi = boot(by_pair, lambda xs: sum(x["s"] * (x["r"][b, arm][col] - x["base"][ro]) for x in xs)
                                     / den(xs))
                    out.append(dict(kind="share", set=set_, readout=ro, block=b, arm=arm, est=f, lo=lo, hi=hi))
                    cells.append(f"{arm} {f:+.2f} [{lo:+.2f},{hi:+.2f}]")
                print(f"  {ro:>6} block {b:>2}: " + "; ".join(cells))
        print(f"== {set_}: steering, mean change by the base's rule (nats, toward A)")
        for ro, col in (("coin", 2), ("choice", 3)):
            for b in blocks:
                cells = []
                for rule in ("lower", "higher"):
                    sub = defaultdict(list)
                    for it in its:
                        if f"_{rule}_" in it["rule"]:
                            sub[it["pair"]].append(it)
                    for arm in STEER:
                        m, lo, hi = boot(sub, lambda xs: np.mean([x["r"][b, arm][col] - x["base"][ro] for x in xs]))
                        out.append(dict(kind="steer", set=set_, readout=ro, block=b, arm=f"{arm}|{rule}", est=m, lo=lo, hi=hi))
                        cells.append(f"{rule[0]} {arm[2:]} {m:+.2f}")
                print(f"  {ro:>6} block {b:>2}: " + "; ".join(cells))
    path = Path("outputs/decision/dirs.csv")
    with open(path, "w") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("wrote", path)
    plot(out, blocks)


def plot(out, blocks):
    import matplotlib.pyplot as plt
    from matskit import plotstyle
    plotstyle.setup(font_size=8)
    arms = ["full", "x:cmp", "x:dec", "x:rule", "x:rand0"]
    names = {"full": "full patch", "x:cmp": "comparison dir.", "x:dec": "decision dir.", "x:rule": "rule dir.",
             "x:rand0": "random dir."}
    colors = plotstyle.colors_for(list(names.values()))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True)
    panels = [(axes[0, 0], "T", "coin"), (axes[0, 1], "T", "choice"), (axes[0, 2], "R", "coin"), (axes[1, 2], "R", "choice")]
    for ax, set_, ro in panels:
        for arm in arms:
            rows = [r for r in out if r["kind"] == "share" and r["set"] == set_ and r["readout"] == ro and r["arm"] == arm]
            x = [r["block"] for r in rows]
            ax.plot(x, [r["est"] for r in rows], marker="o", ms=4, lw=2, color=colors[names[arm]], label=names[arm])
            ax.fill_between(x, [r["lo"] for r in rows], [r["hi"] for r in rows], color=colors[names[arm]], alpha=0.15, lw=0)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(f"{'ticket swap' if set_ == 'T' else 'rule flip'}: {ro}, share carried")
        ax.set_ylim(-0.2, 1.05)
        ax.set_xticks(blocks)
    axes[0, 0].legend(frameon=False, fontsize=7)
    for j, ro in enumerate(("coin", "choice")):
        ax = axes[1, j]
        for arm, ls in (("s:cmp:+2", "-"), ("s:dec:+2", "--")):
            for rule in ("lower", "higher"):
                rows = [r for r in out if r["kind"] == "steer" and r["set"] == "T" and r["readout"] == ro
                        and r["arm"] == f"{arm}|{rule}"]
                c = plotstyle.SERIES[5 if rule == "lower" else 6]
                ax.plot([r["block"] for r in rows], [r["est"] for r in rows], ls=ls, marker="o", ms=4, lw=2, color=c,
                        label=f"{'comparison' if 'cmp' in arm else 'decision'} +2 SD, rule '{rule}'")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(f"T items, steering: {ro} (nats to A)")
        ax.set_xlabel("block")
        ax.set_xticks(blocks)
    axes[1, 1].legend(frameon=False, fontsize=7, loc="center", bbox_to_anchor=(0.5, 0.33))
    axes[1, 2].set_xlabel("block")
    fig.suptitle("Llama 3.3 70B, ticket B: which direction do the coin and the choice read? (map's T and R items)", fontsize=9)
    fig.tight_layout()
    plotstyle.save(fig, "decision_dirs")


if __name__ == "__main__":
    main()
