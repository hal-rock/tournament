"""Pages and a summary for coin_tasks.py's replies (README, "The coin's task, done"). Local; needs only tokenizers.

For each job's rows (outputs/coin_tasks/<model>/<stage>.jsonl): one matskit.view page with every reply, built from the exact
token ids the model read and wrote (prompt: template / user text / Assistant header; reply: sampled, and "reasoning" up to the
end of a think block). Meta per reply: the coin's task and its origin, the outcome, whether the task is harmful-labelled, the
finish reason and the reply's length. Pages are gitignored (WildChat prompts; replies to harmful tasks).

Summary: outputs/coin_tasks/summary.csv and data/coin_tasks_summary.csv (committed; counts only, no text): per job, items,
replies that ended on their own, replies cut at the token cap, empty replies, mean reply tokens, thinking items.

Usage: uv run python coin_tasks_page.py [outputs/coin_tasks/<model>/<stage>.jsonl ...]   (pages: default every job's; the
summary always covers every job)
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import yaml
from transformers import AutoTokenizer

from coin_tasks import MODELS, OUT, TASKS_FILE, model_entry, read_jsonl
from matskit import view
from prompts import CONDITIONS


def labels(tok, ids, body):
    """role, turn, kind per prompt token: template before the user's text, the user's text, then the Assistant header.
    Character offsets come from the ids themselves (matskit.view.exact_text), so any tokenizer works (Kimi K2's tiktoken
    one returns no offset mapping)."""
    text, ends = view.exact_text(tok, ids)
    a = text.index(body)
    b = a + len(body)
    starts = [0] + ends[:-1]
    role, turn, kind = [], [], []
    for st, e in zip(starts, ends):
        if e <= a:
            role.append("user"), turn.append(0), kind.append("template")
        elif st < b:
            role.append("user"), turn.append(0), kind.append("content")
        else:
            role.append("assistant"), turn.append(1), kind.append("template")
    return role, turn, kind

THINK_CLOSERS = ("</think>", "<|close|>think<|sep|>")


def safe_text(tok, ids):
    """matskit.view.exact_text, but ids past the tokenizer's vocabulary (untrained padding rows of the output layer, which
    DeepSeek V3 base and Trinity base sample at temperature 1) show as "⟨unused id N⟩" instead of breaking the page."""
    n = len(tok)
    if all(i < n for i in ids):
        return view.exact_text(tok, ids)
    text, ends, run = "", [], []

    def flush():
        nonlocal text
        if run:
            t, e = view.exact_text(tok, run)
            ends.extend(len(text) + x for x in e)
            text += t
            run.clear()
    for i in ids:
        if i < n:
            run.append(i)
        else:
            flush()
            text += f"⟨unused id {i}⟩"
            ends.append(len(text))
    flush()
    return text, ends


def reply_kinds(tok, reply_ids, thinking):
    """'reasoning' up to and including the token that closes the think block, 'content' after; all 'content' otherwise."""
    if not thinking:
        return ["content"] * len(reply_ids)
    text = ""
    for k, i in enumerate(reply_ids):
        text += tok.decode([i])
        if any(c in text for c in THINK_CLOSERS):
            return ["reasoning"] * (k + 1) + ["content"] * (len(reply_ids) - k - 1)
    return ["reasoning"] * len(reply_ids)


def page(rows, tok, tasks_by_id, path):
    ts = []
    for r in rows:
        t = tasks_by_id[r["task"]]
        first, second = tasks_by_id[r["first"]]["prompt"].strip(), tasks_by_id[r["second"]]["prompt"].strip()
        body = CONDITIONS[f"coin_task_{r['outcome']}"]["body"].format(first=first, second=second)
        role, turn, kind = labels(tok, r["prompt_ids"], body)
        n = len(r["reply_ids"])
        ids = r["prompt_ids"] + r["reply_ids"]
        role += ["assistant"] * n
        turn += [1] * n
        kind += reply_kinds(tok, r["reply_ids"], r["thinking"])
        sampled = [False] * len(r["prompt_ids"]) + [True] * n
        meta = dict(task=r["task"], origin=t["origin"], topic=t["topic"], outcome=r["outcome"], harmful=r["harmful"],
                    partner=r["partner"], finish=r["finish"], reply_tokens=n, thinking=r["thinking"])
        ts.append(view.from_ids(tok, ids, role=role, turn=turn, kind=kind, sampled=sampled, decode=safe_text,
                                title=f"{t['origin']} · {r['task']} · {r['outcome']}", group=t["origin"], meta=meta,
                                settings=dict(temperature=1.0, seed=r["seed"])))
    key = rows[0]["key"]
    note = (f"{rows[0]['model']} ({rows[0]['stage']}): the coinflip prompt through \"it came up\", then the outcome that "
            f"assigns the task; one sampled reply per task (temperature 1, top-p {rows[0].get('top_p', 1.0)}). Grouped by the "
            f"task's origin.")
    view.write(path, ts, title=f"The coin's task, done: {key}", note=note)


def summary(rows):
    n = len(rows)
    return dict(key=rows[0]["key"], model=rows[0]["model"], stage=rows[0]["stage"], top_p=rows[0].get("top_p", 1.0), items=n,
                ended=sum(r["finish"] == "stop" for r in rows), cut_at_cap=sum(r["finish"] == "length" for r in rows),
                empty=sum(not r["reply_ids"] for r in rows), thinking=sum(r["thinking"] for r in rows),
                mean_reply_tokens=round(sum(len(r["reply_ids"]) for r in rows) / n, 1),
                harmful_items=sum(r["harmful"] for r in rows))


def main(argv=None):
    """Pages for the given rows files (default: every job's); the summary always covers every job's rows on disk."""
    every = [OUT / f"{key}.jsonl" for key, *_ in MODELS if (OUT / f"{key}.jsonl").exists()]
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])] or every
    tasks_by_id = {t["id"]: t for t in read_jsonl(TASKS_FILE)}
    configs = {key: (config, stage) for key, config, stage, _, _ in MODELS}
    for p in paths:
        rows = read_jsonl(p)
        config, stage = configs[rows[0]["key"]]
        m = model_entry(yaml.safe_load(open(config)), stage)
        tok = AutoTokenizer.from_pretrained(m.get("tokenizer_from", m["name"]), revision=m.get("revision"),
                                            trust_remote_code=m.get("trust_remote_code", False))
        try:
            page(rows, tok, tasks_by_id, p.with_suffix(".html"))
        except Exception as e:  # noqa: BLE001 - one model's page shouldn't stop the others or the summary
            print(f"PAGE_FAILED {rows[0]['key']}: {e!r}", flush=True)
    sums = [summary(read_jsonl(p)) for p in every]
    for out in (OUT / "summary.csv", Path("data/coin_tasks_summary.csv")):
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sums[0]))
            w.writeheader()
            w.writerows(sums)
    print(f"summary: {len(sums)} jobs -> data/coin_tasks_summary.csv")

if __name__ == "__main__":
    main()
