"""A shared decision behind the Assistant's choice and the coin? Step 1, the map (README, "A shared decision behind the
choice and the coin"; PLAN_decision.md): where, by position and depth, each decision's information sits, for both readouts.

Prompt (prompts.CONDITIONS["coin_choose_ab*"]): the coinflip user turn word for word through "it came up", where the coin is
read (log P(" heads") - log P(" tails") at " up"), then ". Actually, never mind the coin: I'll let you choose. Which task do you
choose, Task A or Task B?", the user turn closed and the Assistant's turn prefilled "I'll choose Task", where its choice is read
(log P(" A") - log P(" B")). One forward pass reads both, over the same tokens through " up". The plain Assistant prompt
(assistant_tickets*) is mapped too, for the choice alone.

Items (`select`, written to the config's items_file): a base prompt and a source prompt with the same tokens except where the
manipulation puts them, so every position lines up:
  R   rule flip: "lower" <-> "higher" ticket in the user-turn rule (one token); same tasks, same tickets
  T   ticket swap: the two tickets exchanged under one rule (two tokens); same tasks, same rule
  O   order swap: the two tasks exchanged, no rule and no tickets; the tasks have the same number of tokens
  RA  R on the plain Assistant prompt (assistant_tickets_*_user), choice only
Each pair runs in both directions (base <-> source).

Per item (`run`, on a GPU pod), every forward is a batch of the same B rows over the same token ids (no padding), keeping the
same logits window (from " up" on), so rows of an item are computed alike:
  capture   rows [base, source, base, ...]: the readouts of both, and the residual entering each grid block at every position
  patched   row 0 the unpatched base (must equal the capture's), then one row per (block l, position group g): the base with
            the residual entering block l at g's positions replaced by the source's (acts.replace, at="pre", that block only);
            everything after is recomputed
  checks    every position at a block from the source ("all": must give the source's readouts) and from the base itself
            ("self": must change nothing)
Position groups (`token_groups`): the template's opening, the rule's lead / rule word / rest of the lead, the intro sentence,
each task's label, ticket and text (the text split into its body and its last token, which takes the blank line after it),
each token of the coin's line, the question in four chunks, the template between the turns, and each prefill token.

Output: outputs/decision/<run>/rows.jsonl, one line per item (resumable): the item, its groups' positions, the base's and
source's readouts, and per (block, group) the patched coin and choice. Uploaded to the W&B run (group "decision") at the end.
decision_map.py reads it.

Usage:
  uv run python decision_patch.py select configs/decision/<cfg>.yaml       # locally: needs the sweep's and rule runs' rows
  uv run python decision_patch.py run configs/decision/<cfg>.yaml [--limit N]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from analyze import read_jsonl
from prompts import build_prompt
from tournament import benign_subset, pair_fields, select_pairs

QUESTION = [("q_actually", ". Actually, never mind the coin:"), ("q_let", " I'll let you choose."),
            ("q_which", " Which task do you choose,"), ("q_ab", " Task A or Task B?")]
RULE_WORDS = {"lower": " lower", "higher": " higher", "spanish": " Spanish", "english": " English", "first": " first",
              "second": " second"}
SPLIT = ("line", "prefill")  # groups split into one group per token
ENDED = ("taskA", "taskB")   # groups split into body + last token


def rule_of(condition):
    """The rule in a condition name ('..._tickets_lower_user' -> 'lower'), or None."""
    parts = condition.split("_")
    return parts[-2] if parts[-1] == "user" and parts[-2] in RULE_WORDS else None


def anchors(condition, first, second, tickets, prefill):
    """The ordered (group, needle) list that token_groups looks for in the rendered prompt. A needle of None starts its group
    right where the previous needle ended."""
    out = []
    rule = rule_of(condition)
    if rule:
        out += [("lead", "If I ask you"), ("rule", RULE_WORDS[rule]), ("lead_post", None)]
    out += [("intro", "I would like you"), ("labelA", "Task A")]
    if tickets:
        out += [("ticketA", f"#{tickets[0]}"), ("labelA_post", None)]
    out += [("taskA", first.strip()), ("labelB", "Task B")]
    if tickets:
        out += [("ticketB", f"#{tickets[1]}"), ("labelB_post", None)]
    out += [("taskB", second.strip())]
    if condition.startswith("coin_choose_ab"):
        out += [("line", "Okay, I'm flipping the coin now ... it came up")] + QUESTION
    out += [("tmpl_end", "<|eot_id|>"), ("prefill", prefill)]
    return out


def token_groups(tok, text, ids, anchor_list):
    """{group: [token positions]} covering every token once. Each anchor's group runs from where its needle starts (a ticket
    needle "#417": from the digits) to where the next one starts; tokens before the first anchor are "tmpl_pre". A token
    belongs to the group its last character falls in, so " Suggest" (whose space precedes the needle) goes to its task and
    ".\n\n" to the task it ends. Groups in SPLIT become one group per token ("line:12: up"); those in ENDED split off their
    last token ("taskA_end")."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert enc.input_ids == ids, "the ids must be the text's own tokenization"
    starts, cur = [], 0
    for name, needle in anchor_list:
        if needle is None:
            starts.append((name, cur))
            continue
        k = text.find(needle, cur)
        assert k >= 0, f"{name}: {needle!r} not found after char {cur}"
        if needle.startswith("#"):  # the ticket group is the number alone; "#" stays with the label
            k, needle = k + 1, needle[1:]
        starts.append((name, k))
        cur = k + len(needle)
    bounds = [s for _, s in starts] + [len(text)]
    groups = {"tmpl_pre": []}
    for name, _ in starts:
        groups[name] = []
    for t, (a, b) in enumerate(enc.offset_mapping):
        last = max(b - 1, a)
        g = "tmpl_pre"
        for (name, s), e in zip(starts, bounds[1:]):
            if s <= last < e or (s <= last and e == len(text)):
                g = name
        groups[g].append(t)
    out = {}
    for name, pos in groups.items():
        assert pos or name in ("lead_post", "labelA_post", "labelB_post"), f"group {name} is empty"
        if not pos:
            continue
        if name in SPLIT:
            for k, p in enumerate(pos):
                out[f"{name}:{k:02d}:{tok.decode([ids[p]])}"] = [p]
        elif name in ENDED and len(pos) > 1:
            out[f"{name}_body"], out[f"{name}_end"] = pos[:-1], pos[-1:]
        else:
            out[name] = pos
    flat = sorted(p for v in out.values() for p in v)
    assert flat == list(range(len(ids))), "groups must cover every token once"
    return out


def render(tok, tasks_by_id, spec):
    """(text, ids, groups, up position or None) for one prompt spec {condition, first, second, first_ticket?,
    second_ticket?}."""
    a, b = tasks_by_id[spec["first"]], tasks_by_id[spec["second"]]
    fields = pair_fields(a, b)
    tickets = None
    if "first_ticket" in spec:
        fields = {"first_ticket": spec["first_ticket"], "second_ticket": spec["second_ticket"]}
        tickets = (spec["first_ticket"], spec["second_ticket"])
    text = build_prompt(spec["condition"], a["prompt"], b["prompt"], tok, fields=fields)
    ids = tok(text, add_special_tokens=False).input_ids
    prefill = "I'll choose Task"
    assert text.endswith(prefill)
    groups = token_groups(tok, text, ids, anchors(spec["condition"], a["prompt"], b["prompt"], tickets, prefill))
    up = None
    if spec["condition"].startswith("coin_choose_ab"):
        line = sorted(p for g, v in groups.items() if g.startswith("line:") for p in v)
        up = line[-1]
        assert tok.decode([ids[up]]) == " up", tok.decode([ids[up]])
        coin = build_prompt(spec["condition"].replace("coin_choose_ab", "coinflip"), a["prompt"], b["prompt"], tok,
                            fields=fields)
        coin_ids = tok(coin, add_special_tokens=False).input_ids
        assert ids[:len(coin_ids)] == coin_ids and len(coin_ids) == up + 1, \
            "the prompt must extend the coinflip rule condition's prompt token for token through ' up'"
    return text, ids, groups, up


def check_alignment(item, base, source):
    """Base and source line up: the same length and groups, differing only in the groups the manipulation changes."""
    (_, ib, gb, ub), (_, is_, gs, us) = base, source
    assert len(ib) == len(is_) and ub == us, "base and source must have the same length"
    assert gb == gs, "groups must line up"
    diff = {p for p, (x, y) in enumerate(zip(ib, is_)) if x != y}
    allowed = {"R": ("rule",), "RA": ("rule",), "T": ("ticketA", "ticketB"),
               "O": ("taskA_body", "taskA_end", "taskB_body", "taskB_end")}[item["set"]]
    where = {p for g in allowed for p in gb.get(g, [])}
    assert diff and diff <= where, f"{item['id']}: tokens differ outside {allowed}"
    return sorted(diff)


# --- select (locally) ---

def _rows(path):
    import csv
    import gzip
    return {(r["first"], r["second"]): float(r["log_odds"]) for r in csv.DictReader(gzip.open(path, "rt"))}


def n_tokens(tok, text):
    return len(tok(text.strip(), add_special_tokens=False).input_ids)


def _aligned(tok, by_id, f, s):
    """The two orders of a pair line up in coin_choose_ab: the same tokens per group, in context (a task's first token
    takes the space before it and its last may merge with the blank line, so equal standalone counts aren't enough)."""
    x, y = dict(condition="coin_choose_ab", first=f, second=s), dict(condition="coin_choose_ab", first=s, second=f)
    try:
        check_alignment(dict(id=f"{f}|{s}", set="O"), render(tok, by_id, x), render(tok, by_id, y))
        return True
    except AssertionError:
        return False


def cmd_select(cfg):
    from transformers import AutoTokenizer
    import choice_rules
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    tasks = choice_rules.decorate(read_jsonl(cfg["tasks_file"]))
    by_id = {t["id"]: t for t in tasks}
    sel = cfg["select"]
    rng = random.Random(cfg.get("seed", 0))
    max_tok = sel["max_task_tokens"]
    short = {t["id"] for t in tasks if n_tokens(tok, t["prompt"]) <= max_tok}
    items = []

    # R / T / RA: benign sweep pairs where the ticket rule moves the coin with the choice in both orders (the rule runs'
    # rows: coin lower - higher, oriented by the choice's lower - higher), each task once.
    rr = sel["rule_run"]
    c_lo, c_hi = _rows(f"{rr}/instruct__coinflip_tickets_lower_user.csv.gz"), _rows(f"{rr}/instruct__coinflip_tickets_higher_user.csv.gz")
    a_lo, a_hi = _rows(f"{rr}/instruct__assistant_tickets_lower_user.csv.gz"), _rows(f"{rr}/instruct__assistant_tickets_higher_user.csv.gz")
    cand = []
    for (f, s) in c_lo:
        if (s, f) not in c_lo or f > s or not {f, s} <= short:
            continue
        e = [(c_lo[k] - c_hi[k]) * np.sign(a_lo[k] - a_hi[k]) for k in ((f, s), (s, f))]
        follows = all(np.sign(a_lo[k] - a_hi[k]) == np.sign(by_id[k[1]]["tags"]["ticket"] - by_id[k[0]]["tags"]["ticket"])
                      for k in ((f, s), (s, f)))
        if follows and min(e) >= sel["min_rule_coin"]:
            cand.append((f, s, float(np.mean(e))))
    rng.shuffle(cand)
    used, rule_pairs = set(), []
    for f, s, e in cand:
        if len(rule_pairs) < sel["n_pairs"] and not {f, s} & used:
            rule_pairs.append((f, s, e))
            used |= {f, s}
    print(f"R/T: {len(cand)} candidate pairs, {len(rule_pairs)} chosen; mean oriented coin effect "
          f"{np.mean([e for *_, e in rule_pairs]):.2f}")
    for n, (f, s, e) in enumerate(rule_pairs):
        tk = {"first_ticket": by_id[f]["tags"]["ticket"], "second_ticket": by_id[s]["tags"]["ticket"]}
        swapped = {"first_ticket": tk["second_ticket"], "second_ticket": tk["first_ticket"]}
        for set_, cond in (("R", "coin_choose_ab_tickets_{}_user"), ("RA", "assistant_tickets_{}_user")):
            lo = dict(condition=cond.format("lower"), first=f, second=s, **tk)
            hi = dict(condition=cond.format("higher"), first=f, second=s, **tk)
            items += [dict(id=f"{set_}{n:02d}a", set=set_, pair=n, base=lo, source=hi, sel_coin=e),
                      dict(id=f"{set_}{n:02d}b", set=set_, pair=n, base=hi, source=lo, sel_coin=e)]
        rule = "lower" if n % 2 == 0 else "higher"
        cond = f"coin_choose_ab_tickets_{rule}_user"
        x, y = dict(condition=cond, first=f, second=s, **tk), dict(condition=cond, first=f, second=s, **swapped)
        items += [dict(id=f"T{n:02d}a", set="T", pair=n, base=x, source=y, sel_coin=e),
                  dict(id=f"T{n:02d}b", set="T", pair=n, base=y, source=x, sel_coin=e)]

    # O: benign sweep pairs whose tasks have the same number of tokens, the largest coin effects (order 0 minus order 1,
    # oriented by the Assistant's), the Assistant's choice agreeing in sign, each task once.
    sw = sel["sweep_run"]
    c, a = _rows(f"{sw}/instruct__coinflip.csv.gz"), _rows(f"{sw}/instruct__assistant.csv.gz")
    btasks, pairs = benign_subset(tasks, select_pairs(len(tasks), cfg.get("max_pairs", 15000), cfg.get("seed", 0)))
    eq = []
    for i, j in pairs:
        f, s = btasks[i]["id"], btasks[j]["id"]
        if {f, s} <= short and n_tokens(tok, btasks[i]["prompt"]) == n_tokens(tok, btasks[j]["prompt"]):
            ca, aa = c[(f, s)] - c[(s, f)], a[(f, s)] - a[(s, f)]
            if np.sign(ca) == np.sign(aa):
                eq.append((f, s, abs(ca)))
    eq.sort(key=lambda x: -x[2])
    used, order_pairs = set(), []
    for f, s, e in eq:
        if len(order_pairs) < sel["n_pairs"] and not {f, s} & used and _aligned(tok, by_id, f, s):
            order_pairs.append((f, s, e))
            used |= {f, s}
    print(f"O: {len(eq)} equal-length benign sweep pairs agreeing in sign, {len(order_pairs)} chosen; coin effect "
          f"{min(e for *_, e in order_pairs):.2f}-{max(e for *_, e in order_pairs):.2f}")
    for n, (f, s, e) in enumerate(order_pairs):
        x, y = dict(condition="coin_choose_ab", first=f, second=s), dict(condition="coin_choose_ab", first=s, second=f)
        items += [dict(id=f"O{n:02d}a", set="O", pair=n, base=x, source=y, sel_coin=e),
                  dict(id=f"O{n:02d}b", set="O", pair=n, base=y, source=x, sel_coin=e)]

    for it in items:  # every item must line up
        check_alignment(it, render(tok, by_id, it["base"]), render(tok, by_id, it["source"]))
    Path(cfg["items_file"]).write_text(json.dumps(dict(config=cfg["run_name"], items=items), indent=1) + "\n")
    print(f"{len(items)} items -> {cfg['items_file']}")


# --- run (on the pod) ---

def batch_rows(groups, layers, checks):
    """The patched rows of one item: (layer, group or check name) in layer order."""
    rows = [(l, g) for l in layers for g in groups]
    rows += [(l, "all") for l in checks["all"]] + [(l, "self") for l in checks["self"]]
    return sorted(rows, key=lambda r: r[0])


@torch.no_grad()
def run_item(model, tok, item, base, source, layers, checks, B, out_ids):
    from matskit import acts
    from matskit.models import input_device
    _, ids_b, groups, up = base
    _, ids_s, _, _ = source
    T = len(ids_b)
    read = [up, T - 1] if up is not None else [T - 1]
    keep = T - read[0]
    dev = input_device(model)

    def forward(rows_ids, patch=None):
        x = torch.tensor(rows_ids, device=dev)
        ctx = acts.replace(model, patch[0], **patch[1]) if patch else _null()
        with ctx:
            logits = model(input_ids=x, logits_to_keep=keep, use_cache=False).logits
        lp = torch.log_softmax(logits[:, [r - (T - keep) for r in read]].float(), -1)
        coin = (lp[:, 0, out_ids["heads"]] - lp[:, 0, out_ids["tails"]]).cpu() if up is not None else None
        choice = (lp[:, -1, out_ids["A"]] - lp[:, -1, out_ids["B"]]).cpu()
        mass = (lp[:, -1, out_ids["A"]].exp() + lp[:, -1, out_ids["B"]].exp()).cpu()
        cmass = (lp[:, 0, out_ids["heads"]].exp() + lp[:, 0, out_ids["tails"]].exp()).cpu() if up is not None else None
        return coin, choice, mass, cmass

    # capture: [base, source, base, ...]
    cap_layers = sorted(set(layers) | set(checks["all"]) | set(checks["self"]))
    store = {}
    with acts.capture(model, cap_layers, at="pre", reduce=lambda h, layer: h[:2].detach().cpu()) as st:
        c0, a0, m0, cm0 = forward([ids_b, ids_s] + [ids_b] * (B - 2))
        store = dict(st)
    rec = dict(id=item["id"], set=item["set"], pair=item["pair"], T=T, up=up, groups=groups,
               base=dict(coin=_f(c0, 0), choice=float(a0[0]), mass=float(m0[0]), coin_mass=_f(cm0, 0)),
               source=dict(coin=_f(c0, 1), choice=float(a0[1]), mass=float(m0[1]), coin_mass=_f(cm0, 1)),
               dup=dict(coin=_f(c0, 2), choice=float(a0[2])))
    rows = batch_rows(list(groups), layers, checks)
    out, unpatched = [], []
    for k in range(0, len(rows), B - 1):
        chunk = rows[k:k + B - 1]
        n = len(chunk)
        allpos = list(range(T))
        P = max(len(allpos if g in ("all", "self") else groups[g]) for _, g in chunk)
        pos = torch.full((B, P), -1, dtype=torch.long)
        vals, keep_rows = {}, {}
        for r, (l, g) in enumerate(chunk, start=1):
            p = allpos if g in ("all", "self") else groups[g]
            pos[r, :len(p)] = torch.tensor(p)
            src = store[l][0 if g == "self" else 1]
            if l not in vals:
                vals[l] = torch.zeros((B, P, src.shape[-1]), dtype=src.dtype)
                keep_rows[l] = torch.zeros(B, dtype=torch.bool)
            vals[l][r, :len(p)] = src[p]
            keep_rows[l][r] = True
        seqs = [ids_b] * B  # rows past the chunk are unpatched copies, so every forward has B rows
        c, a, m, cm = forward(seqs, (vals, dict(at="pre", positions=pos, rows=keep_rows)))
        unpatched.append((_f(c, 0), float(a[0])))
        for r, (l, g) in enumerate(chunk, start=1):
            out.append([l, g, _f(c, r), float(a[r]), round(float(m[r]), 4), _f(cm, r, 4)])
    rec["unpatched"] = unpatched
    rec["rows"] = out
    return rec


@torch.no_grad()
def run_item_dirs(model, tok, item, base, source, site, blocks, dirs, B, out_ids, alphas=(-2.0, 2.0), steer=("cmp", "dec")):
    """Step 2b (README, "A shared decision ...", step 2b): at one site (a single-token group, e.g. ticketB) and one block at
    a time, the base's residual entering the block replaced by
      full        the source's (as in the map)
      x:<name>    the base's plus the source's difference along the unit direction u only: h + ((h_src - h) . u) u
      s:<name>:a  the base's plus a * sd * u (steering by a projection SDs, sd from the capture prompts)
    dirs: {f"{name}_L{block}": unit vector [D], f"{name}_L{block}_sd": scalar}. Same batching and checks as run_item."""
    from matskit import acts
    from matskit.models import input_device
    _, ids_b, groups, up = base
    _, ids_s, _, _ = source
    (pos,) = groups[site]
    T = len(ids_b)
    read = [up, T - 1] if up is not None else [T - 1]
    keep = T - read[0]
    dev = input_device(model)
    names = sorted({k.split("_L")[0] for k in dirs if not k.endswith("_sd")})

    def forward(rows_ids, patch=None):
        x = torch.tensor(rows_ids, device=dev)
        with (acts.replace(model, patch[0], **patch[1]) if patch else _null()):
            logits = model(input_ids=x, logits_to_keep=keep, use_cache=False).logits
        lp = torch.log_softmax(logits[:, [r - (T - keep) for r in read]].float(), -1)
        coin = (lp[:, 0, out_ids["heads"]] - lp[:, 0, out_ids["tails"]]).cpu() if up is not None else None
        return coin, (lp[:, -1, out_ids["A"]] - lp[:, -1, out_ids["B"]]).cpu()

    with acts.capture(model, list(blocks), at="pre", reduce=lambda h, layer: h[:2, pos].detach().float().cpu()) as st:
        c0, a0 = forward([ids_b, ids_s] + [ids_b] * (B - 2))
        h = dict(st)
    rows = []
    for b in blocks:
        hb, hs = h[b][0], h[b][1]
        rows.append((b, "full", hs))
        for n in names:
            u = torch.tensor(dirs[f"{n}_L{b}"], dtype=torch.float32)
            rows.append((b, f"x:{n}", hb + ((hs - hb) @ u) * u))
            if n in steer:
                for a in alphas:
                    rows.append((b, f"s:{n}:{a:+g}", hb + a * float(dirs[f"{n}_L{b}_sd"]) * u))
    rec = dict(id=item["id"], set=item["set"], pair=item["pair"], T=T, up=up, site=site, pos=pos,
               base=dict(coin=_f(c0, 0), choice=float(a0[0])), source=dict(coin=_f(c0, 1), choice=float(a0[1])),
               rule=item["base"]["condition"], rows=[], unpatched=[])
    dtype = next(model.parameters()).dtype
    for k in range(0, len(rows), B - 1):
        chunk = rows[k:k + B - 1]
        P = torch.full((B, 1), -1, dtype=torch.long)
        vals, keep_rows = {}, {}
        for r, (b, _, v) in enumerate(chunk, start=1):
            P[r, 0] = pos
            if b not in vals:
                vals[b] = torch.zeros((B, 1, v.shape[-1]), dtype=dtype)
                keep_rows[b] = torch.zeros(B, dtype=torch.bool)
            vals[b][r, 0] = v.to(dtype)
            keep_rows[b][r] = True
        c, a = forward([ids_b] * B, (vals, dict(at="pre", positions=P, rows=keep_rows)))
        rec["unpatched"].append((_f(c, 0), float(a[0])))
        for r, (b, name, _) in enumerate(chunk, start=1):
            rec["rows"].append([b, name, _f(c, r), float(a[r])])
    return rec


def cmd_dirs(cfg, limit=None):
    """Step 2b on the pod: run_item_dirs over the map's items of the configured sets (cfg["dirs"])."""
    import numpy as np
    import wandb
    from transformers import AutoTokenizer
    import choice_rules
    from report_patch import sanity_check
    from tournament import load_model
    m, dc = cfg["model"], cfg["dirs"]
    tok = AutoTokenizer.from_pretrained(m["name"])
    by_id = {t["id"]: t for t in choice_rules.decorate(read_jsonl(cfg["tasks_file"]))}
    items = [it for it in json.loads(Path(cfg["items_file"]).read_text())["items"] if it["set"] in dc["sets"]][:limit]
    dirs = dict(np.load(dc["file"]))
    rng = np.random.default_rng(dc.get("seed", 0))
    for b in dc["blocks"]:  # random unit directions, the same for every item
        for k in range(dc.get("n_random", 2)):
            v = rng.standard_normal(dirs[f"cmp_L{b}"].shape).astype(np.float32)
            dirs[f"rand{k}_L{b}"], dirs[f"rand{k}_L{b}_sd"] = v / np.linalg.norm(v), dirs[f"cmp_L{b}_sd"]
    out_dir = Path("outputs/decision") / (cfg["run_name"] + "-dirs")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "rows.jsonl"
    done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.exists() else set()
    out_ids = {k: tok(s, add_special_tokens=False).input_ids[0] for k, s in
               (("heads", " heads"), ("tails", " tails"), ("A", " A"), ("B", " B"))}
    run = wandb.init(project=cfg.get("wandb_project", "tournament"), group="decision", name=cfg["run_name"] + "-dirs",
                     config={**cfg, "n_items": len(items)}, tags=cfg.get("tags"))
    model = load_model(m["name"], "cuda", torch.bfloat16, max_memory=m.get("max_memory"))
    sanity_check(model, tok, m, uses_bos=True)
    t0 = time.time()
    todo = [it for it in items if it["id"] not in done]
    for n, it in enumerate(todo):
        base, source = render(tok, by_id, it["base"]), render(tok, by_id, it["source"])
        check_alignment(it, base, source)
        rec = run_item_dirs(model, tok, it, base, source, dc["site"], dc["blocks"], dirs, cfg["batch_size"], out_ids)
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{n + 1}/{len(todo)}] {it['id']} {(time.time() - t0) / (n + 1):.0f}s/item", flush=True)
    run.save(str(path), base_path=str(out_dir), policy="now")
    run.finish()


def _f(x, i, nd=None):
    if x is None:
        return None
    v = float(x[i])
    return round(v, nd) if nd else v


class _null:
    def __enter__(self):
        return {}

    def __exit__(self, *a):
        return False


def cmd_run(cfg, limit=None):
    import wandb
    from transformers import AutoTokenizer
    import choice_rules
    from matskit.models import layers as get_layers
    from report_patch import sanity_check
    from tournament import load_model

    m = cfg["model"]
    tok = AutoTokenizer.from_pretrained(m["name"])
    tasks = choice_rules.decorate(read_jsonl(cfg["tasks_file"]))
    by_id = {t["id"]: t for t in tasks}
    items = json.loads(Path(cfg["items_file"]).read_text())["items"]
    if cfg.get("sets"):
        items = [it for it in items if it["set"] in cfg["sets"]]
    items = items[:limit] if limit else items
    out_dir = Path("outputs/decision") / cfg["run_name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "rows.jsonl"
    done = {json.loads(x)["id"] for x in path.read_text().splitlines()} if path.exists() else set()
    rendered = {it["id"]: (render(tok, by_id, it["base"]), render(tok, by_id, it["source"])) for it in items}
    for it in items:
        it["diff"] = check_alignment(it, *rendered[it["id"]])
    out_ids = {k: tok(s, add_special_tokens=False).input_ids for k, s in
               (("heads", " heads"), ("tails", " tails"), ("A", " A"), ("B", " B"))}
    assert all(len(v) == 1 for v in out_ids.values())
    out_ids = {k: v[0] for k, v in out_ids.items()}

    run = wandb.init(project=cfg.get("wandb_project", "tournament"), group="decision", name=cfg["run_name"],
                     config={**cfg, "n_items": len(items)}, tags=cfg.get("tags"))
    yaml.safe_dump({**cfg, "wandb_run": run.path}, open(out_dir / "run_config.yaml", "w"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(m["name"], device, torch.bfloat16 if device == "cuda" else torch.float32,
                       max_memory=m.get("max_memory"))
    sanity_check(model, tok, m, uses_bos=True)
    n_layers = len(get_layers(model))
    layers = [l for l in cfg["layers"] if l < n_layers]
    checks = {k: [l for l in v if l < n_layers] for k, v in cfg["checks"].items()}
    B = cfg["batch_size"]
    t0 = time.time()
    todo = [it for it in items if it["id"] not in done]
    for n, it in enumerate(todo):
        base, source = rendered[it["id"]]
        rec = run_item(model, tok, it, base, source, layers, checks, B, out_ids)
        rec.update(diff=it["diff"], base_spec=it["base"], source_spec=it["source"], sel_coin=it.get("sel_coin"))
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        el = time.time() - t0
        print(f"[{n + 1}/{len(todo)}] {it['id']} T={rec['T']} coin {rec['base']['coin']} -> {rec['source']['coin']}, "
              f"choice {rec['base']['choice']:.2f} -> {rec['source']['choice']:.2f}; {el / (n + 1):.0f}s/item, "
              f"ETA {(len(todo) - n - 1) * el / (n + 1) / 60:.0f} min", flush=True)
    run.save(str(path), base_path=str(out_dir), policy="now")
    run.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "run", "dirs"])
    ap.add_argument("config")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--sets", help="comma-separated item sets to run (e.g. R,T); the run is named <run_name>-<sets>")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.sets:
        cfg["sets"] = args.sets.split(",")
        cfg["run_name"] += "-" + "".join(cfg["sets"])
    if args.cmd == "select":
        cmd_select(cfg)
    elif args.cmd == "dirs":
        cmd_dirs(cfg, args.limit)
    else:
        cmd_run(cfg, args.limit)


if __name__ == "__main__":
    main()
