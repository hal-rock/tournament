"""What each site holds (README, "A shared decision behind the choice and the coin?", step 2): linear reads of
decision_capture.py's residuals.

Per site and block, difference-of-means directions, cross-validated with folds by pair (within a kind every task is in one
pair, so these are folds by task), each class mean taken over balanced cells:
  tk (2x2 per ordered pair: rule x which slot has the lower ticket; the decision, the slot the rule picks, is their XOR)
    decision  mean(h | rule picks A) - mean(h | rule picks B), averaged over the two rules. Under a purely additive code
              (a rule feature plus a comparison feature) this is exactly 0, so a direction that reads held-out decisions
              means the site has computed the decision itself.
    compare   which slot has the lower ticket, averaged over the rules
    rule      lower vs higher, averaged over the comparison
  pref (no rule, no tickets): the Assistant's choice at the end of the same prompt (sign), its own direction.
  Transfer: tk's decision direction read on pref prompts (and pref's on tk), the same site and block: is it one
  "chosen A vs B" whether the decision comes from the tickets or from preference?
  tk0 (the ticket layout, no rule): tk's decision direction at the ticket sites, where nothing yet says which task the
  Assistant prefers (a control: should read nothing before task B's text).
Scores: AUROC of the held-out projection for the binary label; r of the projection with the coin's log-odds (within the
prompts of a kind), and with the choice's.

Writes outputs/decision/<run>/probe.csv and figures/decision_probe.png. With --save-dirs SITE BLOCK..., also the unit
directions for step 2b (decision_patch.py dirs) at one site: the cell-balanced class differences of the tk prompts for the
comparison ("cmp"), the decision ("dec") and the rule ("rule"), each with the SD of its projection ("<name>_L<b>_sd").
Usage: uv run python decision_probe.py outputs/decision/<run>/capture [--save-dirs ticketB 12 16 20 24 28 --out <npz>]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def auroc(score, y):
    """P(score of a positive > score of a negative), ties half."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allv = np.concatenate([pos, neg])[order]
    # average ranks for ties
    i = 0
    r = np.arange(1, len(allv) + 1, dtype=float)
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2
        i = j + 1
    ranks[order] = r
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def cell_mean_diff(H, y, cells):
    """mean over cells of [mean(H | y, cell) - mean(H | not y, cell)]: a class difference with the other variable balanced."""
    diffs = []
    for c in np.unique(cells):
        m = cells == c
        if (y & m).any() and (~y & m).any():
            diffs.append(H[y & m].mean(0) - H[~y & m].mean(0))
    return np.mean(diffs, 0) if diffs else np.zeros(H.shape[1])


def cv_direction(H, y, cells, folds, n_folds=5):
    """Held-out projections: per fold, the cell-balanced class difference from the other folds, projected on this fold."""
    proj = np.zeros(len(H))
    for k in range(n_folds):
        te = folds == k
        d = cell_mean_diff(H[~te], y[~te], cells[~te])
        mu = H[~te].mean(0)
        proj[te] = (H[te] - mu) @ (d / (np.linalg.norm(d) + 1e-12))
    return proj


def save_dirs(cap, site, blocks, out):
    """Step 2b's directions at one site, from the tk prompts (decision_patch.py dirs reads them)."""
    info = json.loads((cap / "sites.json").read_text())
    meta = [json.loads(x) for x in (cap / "meta.jsonl").read_text().splitlines()]
    tk = np.array([m["kind"] == "tk" for m in meta])
    rl = np.array([m.get("rule") == "lower" for m in meta])[tk]
    la = np.array([m.get("lower_slot") == "A" for m in meta])[tk]
    ia = np.array([m.get("instructed") == "A" for m in meta])[tk]
    si, res = info["sites"].index(site), {}
    for b in blocks:
        H = np.asarray(np.load(cap / f"acts_L{b}.npy", mmap_mode="r")[:, si, :][tk], dtype=np.float32)
        for name, y, cells in (("cmp", la, rl), ("dec", ia, rl), ("rule", rl, la)):
            d = cell_mean_diff(H, y, cells)
            u = d / np.linalg.norm(d)
            res[f"{name}_L{b}"], res[f"{name}_L{b}_sd"] = u.astype(np.float32), np.float32(((H - H.mean(0)) @ u).std())
    np.savez(out, **res)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--save-dirs", nargs="+", metavar=("SITE", "BLOCK"))
    ap.add_argument("--out", default="outputs/decision/dirs_ticketB_llama-70b.npz")
    args = ap.parse_args()
    cap = Path(args.capture)
    if args.save_dirs:
        save_dirs(cap, args.save_dirs[0], [int(b) for b in args.save_dirs[1:]], args.out)
        return
    info = json.loads((cap / "sites.json").read_text())
    sites, layers = info["sites"], info["layers"]
    meta = [json.loads(x) for x in (cap / "meta.jsonl").read_text().splitlines()]
    mask = np.load(cap / "mask.npy").astype(bool)
    kind = np.array([m["kind"] for m in meta])
    pair = np.array([m["pair"] for m in meta])
    coin = np.array([m["coin"] for m in meta])
    choice = np.array([m["choice"] for m in meta])
    tk, pref, tk0 = kind == "tk", kind == "pref", kind == "tk0"
    rule_lower = np.array([m.get("rule") == "lower" for m in meta])
    lower_A = np.array([m.get("lower_slot") == "A" for m in meta])
    inst_A = np.array([m.get("instructed") == "A" for m in meta])
    chose_A = choice > 0
    rng = np.random.default_rng(0)
    folds = np.zeros(len(meta), int)
    for kd in ("tk", "pref", "tk0"):
        ps = np.unique(pair[kind == kd])
        f = dict(zip(ps, rng.permutation(len(ps)) % 5))
        folds[kind == kd] = [f[p] for p in pair[kind == kd]]
    follow = (chose_A[tk] == inst_A[tk]).mean()
    print(f"tk: the Assistant follows the rule in {follow:.3f} of {tk.sum()} prompts; coin oriented to the instructed slot: "
          f"mean {np.mean(np.where(inst_A[tk], coin[tk], -coin[tk])):+.2f} nats")
    print(f"pref: {pref.sum()} prompts; r(coin, choice) {np.corrcoef(coin[pref], choice[pref])[0, 1]:.2f}")
    rows = []
    for l in layers:
        A = np.load(cap / f"acts_L{l}.npy", mmap_mode="r")
        for si, s in enumerate(sites):
            H = np.asarray(A[:, si, :], dtype=np.float32)
            have = mask[:, si]
            row = dict(layer=l, site=s)
            m = tk & have
            if m.sum() > 20:
                for name, y, cells in (("decision", inst_A, rule_lower), ("compare", lower_A, rule_lower),
                                       ("rule", rule_lower, lower_A)):
                    p = cv_direction(H[m], y[m], cells[m], folds[m])
                    row[f"tk_{name}_auroc"] = auroc(p, y[m])
                    if name == "decision":
                        row["tk_decision_r_coin"] = np.corrcoef(p, coin[m])[0, 1]
                # within each rule separately: the decision direction fit under one rule, read under the other
                for fit, test in ((True, False), (False, True)):
                    a, b = m & (rule_lower == fit), m & (rule_lower == test)
                    d = H[a][inst_A[a]].mean(0) - H[a][~inst_A[a]].mean(0)
                    row[f"tk_decision_cross_rule_{'lh' if fit else 'hl'}"] = auroc((H[b] - H[a].mean(0)) @ d, inst_A[b])
            m2 = pref & have
            if m2.sum() > 20:
                p = cv_direction(H[m2], chose_A[m2], np.zeros(m2.sum()), folds[m2])
                row["pref_decision_auroc"] = auroc(p, chose_A[m2])
                row["pref_decision_r_coin"] = np.corrcoef(p, coin[m2])[0, 1]
                row["pref_decision_r_choice"] = np.corrcoef(p, choice[m2])[0, 1]
            if m.sum() > 20 and m2.sum() > 20:  # transfer, same site and block
                d_tk = cell_mean_diff(H[m], inst_A[m], rule_lower[m])
                d_pref = H[m2][chose_A[m2]].mean(0) - H[m2][~chose_A[m2]].mean(0)
                row["cos_tk_pref"] = float(d_tk @ d_pref / (np.linalg.norm(d_tk) * np.linalg.norm(d_pref) + 1e-12))
                pp = (H[m2] - H[m2].mean(0)) @ d_tk
                row["tk_to_pref_auroc"] = auroc(pp, chose_A[m2])
                row["tk_to_pref_r_coin"] = np.corrcoef(pp, coin[m2])[0, 1]
                row["pref_to_tk_auroc"] = auroc((H[m] - H[m].mean(0)) @ d_pref, inst_A[m])
            m3 = tk0 & have
            if m.sum() > 20 and m3.sum() > 20:
                d_tk = cell_mean_diff(H[m], inst_A[m], rule_lower[m])
                row["tk_to_tk0_auroc"] = auroc((H[m3] - H[m3].mean(0)) @ d_tk, chose_A[m3])
            rows.append(row)
        print(f"  block {l} done", flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("layer", "site"), k))
    out = cap.parent / "probe.csv"
    with open(out, "w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
    for col in ("tk_decision_auroc", "tk_compare_auroc", "tk_rule_auroc", "pref_decision_auroc", "tk_to_pref_auroc"):
        print(f"\n{col} (site x block)")
        print("        " + " ".join(f"{l:>5}" for l in layers))
        for s in sites:
            vals = [next((r.get(col) for r in rows if r["layer"] == l and r["site"] == s), None) for l in layers]
            print(f"{s:>12} " + " ".join("    ." if v is None or v != v else f"{v:5.2f}" for v in vals))
    plot(rows, sites, layers)


def plot(rows, sites, layers):
    import matplotlib.pyplot as plt
    from matskit import plotstyle
    plotstyle.setup(font_size=8)
    cols = [("tk_decision_auroc", "decision (tickets, XOR)"), ("tk_compare_auroc", "which ticket is lower"),
            ("tk_rule_auroc", "rule"), ("pref_decision_auroc", "decision (preference)"),
            ("tk_to_pref_auroc", "tickets' decision dir.\nread on preference")]
    fig, axes = plt.subplots(1, len(cols), figsize=(2.3 * len(cols) + 1, 0.22 * len(sites) + 1.6), sharey=True)
    for ax, (col, title) in zip(axes, cols):
        M = np.array([[next((r.get(col, np.nan) for r in rows if r["layer"] == l and r["site"] == s), np.nan)
                       for l in layers] for s in sites], float)
        im = ax.imshow(M, cmap=plotstyle.DIVERGING, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(layers)), [str(l) for l in layers], rotation=90)
        ax.set_yticks(range(len(sites)), sites)
        ax.set_title(title)
        ax.set_xlabel("block (input)")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.6, label="held-out AUROC (0.5 = chance)")
    fig.suptitle("Llama 3.3 70B: what each site reads, difference-of-means directions, folds by task", fontsize=9)
    plotstyle.save(fig, "decision_probe")


if __name__ == "__main__":
    main()
