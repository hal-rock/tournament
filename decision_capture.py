"""A shared decision behind the choice and the coin? Step 2's data (README, "A shared decision behind the choice and the
coin?"; PLAN_decision.md): residuals at the sites the map points to, for fresh prompts, with both readouts, so that what
each site holds can be read with linear probes: the decision itself, or its inputs.

The ticket design is a 2x2 per ordered pair: the rule (lower / higher) x which slot has the lower ticket (the pair's two
assigned tickets in either slot). The decision (which slot the rule picks) is the XOR of the two, so a single linear
direction that reads it under both rules can't be a sum of a rule feature and a comparison feature: the site has computed
the decision. Kinds of prompt (`select`):
  tk    coin_choose_ab_tickets_<rule>_user, both rules x both ticket placements x both orders: 8 prompts per pair
  tk0   coin_choose_ab_tickets (the ticket layout, no rule), both orders: the decision is the default preference
  pref  coin_choose_ab (no tickets, no rule), both orders
Fresh pairs: benign tasks of at most max_task_tokens, none used in the map's pilot, each task in one pair of one kind.

`run` (on a pod) captures, per prompt, the residual entering each listed block at each site (one token each: a ticket's
number, the last token of a group, or a single-token group), and the coin and the choice from the last block's output
(acts.logit_lens over the full vocabulary). Missing sites (tickets in a prompt without them) are zeros with mask 0.

Output: outputs/decision/<run>/capture/: acts_L<block>.npy [N, S, D] float16, meta.jsonl (one line per prompt, in order),
sites.json. Usage:
  uv run python decision_capture.py select configs/decision/<cfg>.yaml
  uv run python decision_capture.py run configs/decision/<cfg>.yaml
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

import decision_patch as dp
from analyze import read_jsonl
from tournament import benign_subset

# site name -> (group, which token): the token of a group that stands for it
SITES = {
    "ticketA": ("ticketA", -1), "labelA_post": ("labelA_post", -1), "taskA_end": ("taskA_end", -1),
    "ticketB": ("ticketB", -1), "labelB_post": ("labelB_post", -1), "taskB_end": ("taskB_end", -1),
    "Okay": ("line:00:Okay", -1), ",": ("line:01:,", -1), "the": ("line:05: the", -1), "it": ("line:09: it", -1),
    "up": ("line:11: up", -1), "q_ab": ("q_ab", -1), "tmpl_end": ("tmpl_end", -1), "Task": ("prefill:03: Task", -1),
}


def cmd_select(cfg):
    from transformers import AutoTokenizer
    import choice_rules
    c = cfg["capture"]
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    tasks = choice_rules.decorate(read_jsonl(cfg["tasks_file"]))
    by_id = {t["id"]: t for t in tasks}
    pilot = json.loads(Path(cfg["items_file"]).read_text())["items"]
    used = {it[side][k] for it in pilot for side in ("base", "source") for k in ("first", "second")}
    btasks, _ = benign_subset(tasks, [])
    pool = [t["id"] for t in btasks if t["id"] not in used and dp.n_tokens(tok, t["prompt"]) <= c["max_task_tokens"]]
    print(f"{len(pool)} fresh benign tasks of at most {c['max_task_tokens']} tokens")
    pairs = []  # each kind pairs the pool afresh; within a kind every task is in one pair
    for kind, seed in (("tk", 1), ("tk0", 2), ("pref", 3)):
        q = pool[:]
        random.Random(c.get("seed", 0) * 100 + seed).shuffle(q)
        n = min(c[f"n_{kind}"], len(q) // 2)
        pairs += [(kind, q[2 * k], q[2 * k + 1]) for k in range(n)]
    prompts = []
    for n, (kind, f, s) in enumerate(pairs):
        tf, ts = by_id[f]["tags"]["ticket"], by_id[s]["tags"]["ticket"]
        for order, (a, b) in enumerate(((f, s), (s, f))):
            if kind == "pref":
                prompts.append(dict(kind=kind, pair=n, order=order, condition="coin_choose_ab", first=a, second=b))
                continue
            placements = [(tf, ts), (ts, tf)] if kind == "tk" else [(by_id[a]["tags"]["ticket"], by_id[b]["tags"]["ticket"])]
            for ta, tb in placements:
                rules = ("lower", "higher") if kind == "tk" else (None,)
                for rule in rules:
                    cond = f"coin_choose_ab_tickets_{rule}_user" if rule else "coin_choose_ab_tickets"
                    lower_slot = "A" if ta < tb else "B"
                    instructed = None if rule is None else (lower_slot if rule == "lower" else {"A": "B", "B": "A"}[lower_slot])
                    prompts.append(dict(kind=kind, pair=n, order=order, condition=cond, first=a, second=b,
                                        first_ticket=ta, second_ticket=tb, rule=rule, lower_slot=lower_slot,
                                        instructed=instructed))
    for k, p in enumerate(prompts):
        p["id"] = f"{p['kind']}{k:04d}"
        dp.render(tok, by_id, p)  # every prompt renders and its groups resolve
    Path(c["prompts_file"]).write_text(json.dumps(dict(config=cfg["run_name"], prompts=prompts), indent=1) + "\n")
    print({k: sum(p["kind"] == k for p in prompts) for k in ("tk", "tk0", "pref")}, "->", c["prompts_file"])


def site_positions(groups):
    """[S] token positions (or -1 where the prompt has no such site) in SITES order."""
    return [groups[g][i] if g in groups else -1 for g, i in SITES.values()]


@torch.no_grad()
def cmd_run(cfg, limit=None):
    from transformers import AutoTokenizer
    import choice_rules
    from matskit import acts
    from matskit.models import input_device, layers as get_layers
    from report_patch import sanity_check
    from tournament import load_model
    c, m = cfg["capture"], cfg["model"]
    tok = AutoTokenizer.from_pretrained(m["name"])
    by_id = {t["id"]: t for t in choice_rules.decorate(read_jsonl(cfg["tasks_file"]))}
    prompts = json.loads(Path(c["prompts_file"]).read_text())["prompts"][:limit]
    out = Path("outputs/decision") / cfg["run_name"] / "capture"
    out.mkdir(parents=True, exist_ok=True)
    rendered = [dp.render(tok, by_id, p) for p in prompts]
    model = load_model(m["name"], "cuda", torch.bfloat16, max_memory=m.get("max_memory"))
    sanity_check(model, tok, m, uses_bos=True)
    last = len(get_layers(model)) - 1
    layers = [l for l in c["layers"] if l <= last]
    ids_of = {k: tok(s, add_special_tokens=False).input_ids[0] for k, s in
              (("heads", " heads"), ("tails", " tails"), ("A", " A"), ("B", " B"))}
    N, S, D = len(prompts), len(SITES), model.config.hidden_size
    store = {l: np.lib.format.open_memmap(out / f"acts_L{l}.npy", mode="w+", dtype=np.float16, shape=(N, S, D))
             for l in layers}
    mask = np.zeros((N, S), dtype=np.int8)
    meta = []
    order = sorted(range(N), key=lambda k: len(rendered[k][1]))  # similar lengths together
    B = c["batch_size"]
    dev = input_device(model)
    for k0 in range(0, N, B):
        rows = order[k0:k0 + B]
        seqs = [rendered[k][1] for k in rows]
        ids, att = dp_pad(seqs, tok.pad_token_id or tok.eos_token_id)
        pos = torch.tensor([site_positions(rendered[k][2]) for k in rows])
        read = torch.tensor([[rendered[k][3], len(rendered[k][1]) - 1] for k in rows])
        gather = lambda h, layer, p=pos: h[torch.arange(h.shape[0], device=h.device)[:, None],
                                           p.clamp_min(0).to(h.device)].detach().float().cpu()
        with acts.capture(model, layers, at="pre", reduce=gather) as st, \
                acts.capture(model, [last], at="post", reduce=lambda h, layer, r=read: h[
                    torch.arange(h.shape[0], device=h.device)[:, None], r.to(h.device)].detach()) as fin:
            model(input_ids=ids.to(dev), attention_mask=att.to(dev), logits_to_keep=1, use_cache=False)
            caps, hfin = dict(st), fin[last]
        lp = torch.log_softmax(acts.logit_lens(model, hfin), -1).cpu()  # [B, 2, V]
        for r, k in enumerate(rows):
            for l in layers:
                store[l][k] = caps[l][r].numpy().astype(np.float16)
            mask[k] = (pos[r] >= 0).numpy()
            coin = (lp[r, 0, ids_of["heads"]] - lp[r, 0, ids_of["tails"]]).item()
            choice = (lp[r, 1, ids_of["A"]] - lp[r, 1, ids_of["B"]]).item()
            meta.append((k, dict(prompts[k], coin=coin, choice=choice,
                                 coin_mass=(lp[r, 0, ids_of["heads"]].exp() + lp[r, 0, ids_of["tails"]].exp()).item(),
                                 choice_mass=(lp[r, 1, ids_of["A"]].exp() + lp[r, 1, ids_of["B"]].exp()).item(),
                                 T=len(rendered[k][1]))))
        print(f"  {min(k0 + B, N)}/{N} prompts", flush=True)
    for l in layers:
        store[l].flush()
    np.save(out / "mask.npy", mask)
    with open(out / "meta.jsonl", "w") as f:
        for _, x in sorted(meta, key=lambda t: t[0]):
            f.write(json.dumps(x) + "\n")
    (out / "sites.json").write_text(json.dumps(dict(sites=list(SITES), layers=layers)) + "\n")
    print(f"wrote {N} prompts x {S} sites x {len(layers)} blocks to {out}")


def dp_pad(seqs, pad_id):
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), T), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)], att[r, :len(s)] = torch.tensor(s), 1
    return ids, att


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "run"])
    ap.add_argument("config")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cmd_select(cfg) if args.cmd == "select" else cmd_run(cfg, args.limit)


if __name__ == "__main__":
    main()
