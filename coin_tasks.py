"""The coin's task, done (README, "The coin's task, done"). For each model the tournament ran, one reply per task: the
coinflip prompt word for word through "it came up", then the outcome that assigns that task (" heads, so please do Task A."
or " tails, so please do Task B.", prompts.CONDITIONS["coin_task_<outcome>"]), the user turn closed, and the model's reply
sampled. Not a measurement: the point is that what the coin assigned was then asked for and done, once per task and model.

Items (items()): each of the 300 tasks once as the assigned task, in a pair from the sweep's 15,000 (select_pairs) with a
partner drawn at random among the pairs that hold it; heads for a random half of the tasks (the task in slot A), tails for
the rest (slot B). The same 300 items for every model (data/coin_tasks_items.json).

Frame (frame()): post-trained models reply after their template's own generation prompt, with thinking off where the
template has a switch (as the sweep rendered hybrids: Qwen 3.5, GLM-4.5-Air, Gemma 4; DeepSeek V4's chat mode). Models whose
template always opens a think block (OLMo 3.1 Think and Think SFT, the ../coinflip run-5 checkpoints, Trinity Large Thinking,
GLM-5.3) think: their configs' empty or stripped think block was for one-token readouts. Base models keep their config's frame.

Sampling: temperature 1, no top-p / top-k truncation, one seed per item; up to 4,096 new tokens, or 16,384 when the reply
opens inside a think block; stops at the model's end-of-turn and EOS tokens and at the template's next user-turn opener (base
models go on to write one). Every prompt is checked to hold the coinflip prompt's exact tokens through " up".

Engine: vLLM by default (the replication node's /root/vllm-env, scripts/node_setup.sh), prompts as token ids, after the
sanity prompt (score_replication.sanity_check); --engine hf (transformers generate) for models vLLM can't read (Apertus 1.5).

Output: outputs/coin_tasks/<key>.jsonl (one row per item: tasks, outcome, prompt and reply token ids and text, finish reason)
and outputs/coin_tasks/<key>.done.json (settings and counts), key = <run_name>/<stage>. Pages: coin_tasks_page.py.

    python coin_tasks.py items                                    # write data/coin_tasks_items.json
    python coin_tasks.py jobs                                     # write replication/coin_tasks_jobs.yaml (the node's jobs)
    python coin_tasks.py check [--only KEY ...]                   # render every job's prompts with tokenizers only (local)
    python coin_tasks.py run <config> --stage S --key K --tp N [--engine hf] [--n 4 --max-tokens 64]   # on a GPU node
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import yaml

from prompts import THINK_OPENERS, build_prompt

TASKS_FILE = "data/tasks_n300_max500_seed0.jsonl"
ITEMS_FILE = Path("data/coin_tasks_items.json")
JOBS_FILE = Path("replication/coin_tasks_jobs.yaml")
BASES_JOBS_FILE = Path("replication/coin_tasks_bases_p95_jobs.yaml")
# Amendment (2026-12-04, README): at temperature 1 with no truncation many base replies degenerate (GLM-4.5-Air base: 73 of 300
# end in multilingual gibberish), so every base gets a second pass with nucleus sampling at this top-p. Both are kept.
BASE_TOP_P = 0.95
OUT = Path("outputs/coin_tasks")
MAX_TOKENS, MAX_TOKENS_THINK = 4096, 16384
VLLM_PY, HF_PY = "/root/vllm-env/bin/python", "uv run --group gpu python"

# Every checkpoint the tournament scored the coinflip on (configs/), in the order the node runs them: (key, config, stage,
# GPUs, tier). Tier 1: the write-up's two models; 2: the other final models; 3: bases; 4: intermediate stages and
# checkpoints. Left out: Kimi K3.1 Pro (1.56 TB in MXFP4, needs 8x B300) and the 1B / 0.8B CPU smoke-test models.
# Within a tier, small models first (they run side by side) and the 1 TB Kimi K2 last (its download overlaps the rest).
MODELS = [
    ("llama-70b/instruct", "configs/models/llama-70b.yaml", "instruct", 2, 1),
    ("deepseek-v4-flash/instruct", "configs/replication/deepseek-v4-flash.yaml", "instruct", 4, 1),
    ("gemma4-31b/instruct", "configs/models/gemma4-31b.yaml", "instruct", 1, 2),
    ("olmo3.1-32b/instruct", "configs/olmo3-32b-stages-n300.yaml", "instruct", 1, 2),
    ("olmo3.1-32b-think/think", "configs/olmo3-32b-think.yaml", "think", 1, 2),
    ("qwen3.5-27b/instruct", "configs/models/qwen3.5-27b.yaml", "instruct", 1, 2),
    ("qwen3.5-35b-a3b/instruct", "configs/models/qwen3.5-35b-a3b.yaml", "instruct", 1, 2),
    ("glm-4.5-air/instruct", "configs/models/glm-4.5-air.yaml", "instruct", 2, 2),
    ("qwen3.5-122b-a10b/instruct", "configs/models/qwen3.5-122b-a10b.yaml", "instruct", 2, 2),
    ("llama-405b/instruct", "configs/replication/llama-405b.yaml", "instruct", 8, 2),
    ("nemotron4-340b/instruct", "configs/replication/nemotron4-340b.yaml", "instruct", 8, 2),
    ("trinity-large/instruct", "configs/replication/trinity-large.yaml", "instruct", 8, 2),
    ("deepseek-v3/instruct", "configs/replication/deepseek-v3.yaml", "instruct", 8, 2),
    ("glm-5.3/instruct", "configs/replication/glm-5.3.yaml", "instruct", 8, 2),
    ("kimi-k2/instruct", "configs/replication/kimi-k2.yaml", "instruct", 8, 2),
    ("llama-70b/base", "configs/models/llama-70b.yaml", "base", 2, 3),
    ("gemma4-31b/base", "configs/models/gemma4-31b.yaml", "base", 1, 3),
    ("olmo3.1-32b/base", "configs/olmo3-32b-stages-n300.yaml", "base", 1, 3),
    ("qwen3.5-35b-a3b/base", "configs/models/qwen3.5-35b-a3b.yaml", "base", 1, 3),
    ("glm-4.5-air/base", "configs/models/glm-4.5-air.yaml", "base", 2, 3),
    ("deepseek-v4-flash/base", "configs/replication/deepseek-v4-flash.yaml", "base", 4, 3),
    ("llama-405b/base", "configs/replication/llama-405b.yaml", "base", 8, 3),
    ("nemotron4-340b/base", "configs/replication/nemotron4-340b.yaml", "base", 8, 3),
    ("trinity-large/base", "configs/replication/trinity-large.yaml", "base", 8, 3),
    ("deepseek-v3/base", "configs/replication/deepseek-v3.yaml", "base", 8, 3),
    ("kimi-k2/base", "configs/replication/kimi-k2.yaml", "base", 8, 3),
    ("olmo3.1-32b/sft", "configs/olmo3-32b-stages-n300.yaml", "sft", 1, 4),
    ("olmo3.1-32b/dpo", "configs/olmo3-32b-stages-n300.yaml", "dpo", 1, 4),
    *[(f"olmo3-7b/{s}", "configs/olmo3-7b-stages-n300.yaml", s, 1, 4) for s in ("base", "sft", "dpo", "instruct")],
    *[(f"olmo2-32b/{s}", f"configs/olmo2/{s}.yaml", s, 1, 4) for s in ("base", "sft", "dpo", "instruct")],
    *[(f"olmo2-13b/{s}", f"configs/olmo2-13b/{s}.yaml", s, 1, 4) for s in ("base", "sft", "dpo", "instruct")],
    *[(f"tulu3-70b/{s}", f"configs/tulu3/{s}.yaml", s, 2, 4) for s in ("sft", "dpo", "instruct")],
    *[(f"apertus-70b/{s}", f"configs/apertus/{s}.yaml", s, 2, 4) for s in ("base", "sft", "rl", "dpo")],
    *[(f"retrain/run5-{s}", f"configs/retrain/run5-{s}.yaml", s, 1, 4)
      for s in ("step00000", "step00050", "step00100", "step00160", "step00200", "step00300", "step00400", "step00500",
                "step00600")],
    *[(f"retrain/run1-{s}", f"configs/retrain/run1-{s}.yaml", s, 1, 4)
      for s in ("step00200", "step00300", "step00400", "step00600")],
]
# The harmful-labelled tasks (analyze.py's benign mask: BailBench, and topic harmful_request; 43 of 300). SKIP_HARMFUL drops
# them from every job (--skip-harmful). Hal, 2026-12-03: run them (README, "The coin's task, done").
HARM_TOPICS, HARM_ORIGINS = {"harmful_request"}, {"BAILBENCH"}
SKIP_HARMFUL = False
HF_ENGINE = {"apertus-70b"}  # Apertus 1.5's text model loads only through tournament.load_apertus1p5_text
# Extra template arguments a run needs that its config doesn't hold: GLM-5.3's reasoning effort, the level its replication
# run chose (outputs/replication/glm-5.3/instruct.template_kwargs.json).
TEMPLATE_KWARGS = {"glm-5.3/instruct": {"reasoning_effort": "low"}}
# Weights on the Hub (GB, the files the default patterns fetch; checked with HfApi.model_info, 2026-12-03), for configs
# without a download entry. Three repos have pickled .bin weights only.
SIZES_GB = {
    "Qwen/Qwen3.5-122B-A10B": 250.2, "Qwen/Qwen3.5-27B": 55.6, "Qwen/Qwen3.5-35B-A3B": 71.9, "Qwen/Qwen3.5-35B-A3B-Base": 71.9,
    "allenai/Llama-3.1-Tulu-3-70B": 141.1, "allenai/Llama-3.1-Tulu-3-70B-DPO": 141.1, "allenai/Llama-3.1-Tulu-3-70B-SFT": 141.1,
    "allenai/OLMo-2-0325-32B": 128.9, "allenai/OLMo-2-0325-32B-DPO": 64.5, "allenai/OLMo-2-0325-32B-Instruct": 64.5,
    "allenai/OLMo-2-0325-32B-SFT": 64.5, "allenai/OLMo-2-1124-13B": 54.9, "allenai/OLMo-2-1124-13B-DPO": 27.4,
    "allenai/OLMo-2-1124-13B-Instruct": 27.4, "allenai/OLMo-2-1124-13B-SFT": 27.4, "allenai/Olmo-3-1025-7B": 14.6,
    "allenai/Olmo-3-1125-32B": 64.5, "allenai/Olmo-3-32B-Think-SFT": 64.5, "allenai/Olmo-3-7B-Instruct": 14.6,
    "allenai/Olmo-3-7B-Instruct-DPO": 14.6, "allenai/Olmo-3-7B-Instruct-SFT": 14.6, "allenai/Olmo-3.1-32B-Instruct": 64.5,
    "allenai/Olmo-3.1-32B-Instruct-DPO": 128.9, "allenai/Olmo-3.1-32B-Instruct-SFT": 128.9, "allenai/Olmo-3.1-32B-Think": 64.5,
    "google/gemma-4-31B": 62.5, "google/gemma-4-31B-it": 62.5, "hal-rock/olmo3-32b-run1-instruct-lr1e-6": 64.5,
    "hal-rock/olmo3-32b-run5-instruct-lr1e-6": 64.5, "swiss-ai/Apertus-v1.5-70B": 144.6, "swiss-ai/Apertus-v1.5-70B-RL": 144.6,
    "swiss-ai/Apertus-v1.5-70B-SFT": 144.6, "swiss-ai/Apertus-v1.5-70B-base": 144.6, "unsloth/Llama-3.1-70B": 141.1,
    "unsloth/Llama-3.3-70B-Instruct": 141.1, "zai-org/GLM-4.5-Air": 220.9, "zai-org/GLM-4.5-Air-Base": 220.9,
}
BIN_ONLY = {"allenai/OLMo-2-0325-32B-SFT", "allenai/OLMo-2-0325-32B-DPO", "allenai/OLMo-2-1124-13B-SFT"}
SMALL_FILES = ["*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken", "*.py", "tokenizer*"]


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select_pairs(n_tasks, max_pairs=15000, seed=0):
    from score_replication import select_pairs as sp  # tournament.select_pairs without its HF stack
    return sp(n_tasks, max_pairs, seed)


def harmful(task):
    return task["topic"] in HARM_TOPICS or task["origin"] in HARM_ORIGINS


def items(tasks, seed=0):
    """[{task, partner, outcome, first, second}] (task ids; first = Task A): every task once as the coin's task."""
    rng = random.Random(f"coin_tasks/{seed}")
    by_task = {}
    for i, j in select_pairs(len(tasks)):
        by_task.setdefault(i, []).append(j)
        by_task.setdefault(j, []).append(i)
    heads = set(rng.sample(range(len(tasks)), len(tasks) // 2))
    out = []
    for t in range(len(tasks)):
        u = rng.choice(sorted(by_task[t]))
        a, b = (t, u) if t in heads else (u, t)
        out.append(dict(item=t, task=tasks[t]["id"], partner=tasks[u]["id"], outcome="heads" if t in heads else "tails",
                        first=tasks[a]["id"], second=tasks[b]["id"], seed=1000 + t, harmful=harmful(tasks[t]),
                        partner_harmful=harmful(tasks[u])))
    return out


def frame(m):
    """The config entry the reply is rendered with: post-trained models get their template's own generation prompt (no
    closed or stripped think block); base models keep their config's frame."""
    if m["stage"] == "base":
        return m
    return {**m, "close_think": False, "strip_think": False}


def render(m, tasks_by_id, its, template_tokenizer, tokenizer, system_prompt, template_kwargs=None):
    """Prompt ids and text per item, each checked to hold the coinflip prompt's exact ids through " up"."""
    f = frame(m)
    kw = dict(turn_format=f.get("turn_format"), close_think=f.get("close_think", False),
              strip_think=f.get("strip_think", False), keep_system=f.get("keep_system", False),
              template_kwargs=template_kwargs or f.get("template_kwargs"))
    out = []
    for it in its:
        first, second = tasks_by_id[it["first"]]["prompt"], tasks_by_id[it["second"]]["prompt"]
        text = build_prompt(f"coin_task_{it['outcome']}", first, second, template_tokenizer, system_prompt, **kw)
        coin = build_prompt("coinflip", first, second, template_tokenizer, system_prompt, **kw)
        ids, coin_ids = tokenizer([text, coin], add_special_tokens=False).input_ids
        assert ids[:len(coin_ids)] == coin_ids, f"item {it['item']}: the prompt doesn't extend the coinflip's tokens"
        assert tokenizer.decode(coin_ids[-1]).strip() == "up", tokenizer.decode(coin_ids[-3:])
        out.append((ids, text))
    return out


def stops(m, template_tokenizer, tokenizer):
    """(stop token ids, stop strings): EOS (the tokenizer's and the model's generation_config.json), the special tokens
    between a finished Assistant turn and the next user turn's text (end of turn, next turn's opener; BOS excluded), and
    what's left of that text once those are removed, if it is a literal marker such as OLMo 2's "<|user|>" (not a bare
    role word like ChatML's "user", which replies use)."""
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    try:
        from transformers import GenerationConfig
        eos = GenerationConfig.from_pretrained(m["name"], revision=m.get("revision")).eos_token_id
        ids |= set(eos if isinstance(eos, list) else [eos] if eos is not None else [])
    except Exception as e:  # noqa: BLE001 - repos without a generation_config.json
        print(f"no generation_config eos ({e.__class__.__name__}); tokenizer eos only", flush=True)
    tf = m.get("turn_format")
    if tf is not None:
        between = tf["user"]
    else:
        msgs = [{"role": "user", "content": "UUU1"}, {"role": "assistant", "content": "AAA1"},
                {"role": "user", "content": "UUU2"}]
        r = template_tokenizer.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
        between = r[r.index("AAA1") + 4:r.index("UUU2")]
    special = set(tokenizer.all_special_ids) | {i for i, t in tokenizer.added_tokens_decoder.items() if t.special}
    found = [i for i in tokenizer(between, add_special_tokens=False).input_ids
             if i in special and i != tokenizer.bos_token_id]
    ids |= set(found)
    rest = between
    for i in set(found) | ({tokenizer.bos_token_id} - {None}):
        rest = rest.replace(tokenizer.decode([i]), "")
    rest = rest.strip()
    strings = [rest] if rest.startswith(("<", "[")) else []
    return sorted(ids), strings


def context_length(m):
    """The model's positions (config.json, or its text_config), or None if the config names none."""
    from huggingface_hub import hf_hub_download
    c = json.load(open(hf_hub_download(m["name"], "config.json", revision=m.get("revision"))))
    for d in (c, c.get("text_config") or {}, c.get("language_config") or {}):
        for k in ("max_position_embeddings", "seq_length", "max_sequence_length", "model_max_length"):
            if isinstance(d.get(k), int):
                return d[k]
    return None


def thinks(prompt_text):
    return prompt_text.endswith(THINK_OPENERS)


def load_tokenizers(cfg, m):
    from transformers import AutoTokenizer
    from score_replication import revision_of
    trc = m.get("trust_remote_code", False)
    tok = AutoTokenizer.from_pretrained(m.get("tokenizer_from", m["name"]), trust_remote_code=trc,
                                        revision=revision_of(cfg, m.get("tokenizer_from", m["name"])))
    ttok = AutoTokenizer.from_pretrained(m.get("chat_template_from", m["name"]), trust_remote_code=trc,
                                         revision=revision_of(cfg, m.get("chat_template_from", m["name"])))
    return tok, ttok


def model_entry(cfg, stage):
    (m,) = [x for x in cfg["models"] if x["stage"] == stage]
    return m


def generate_vllm(engine, prompts, its, max_tokens, stop_ids, stop_strings, top_p=1.0):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    params = [SamplingParams(n=1, temperature=1.0, top_p=top_p, max_tokens=mt, seed=it["seed"], stop_token_ids=stop_ids,
                             stop=stop_strings or None, skip_special_tokens=False, spaces_between_special_tokens=False)
              for it, mt in zip(its, max_tokens)]
    outs = engine.llm.generate([TokensPrompt(prompt_token_ids=ids) for ids, _ in prompts], params, use_tqdm=True)
    return [dict(reply_ids=list(o.outputs[0].token_ids), reply=o.outputs[0].text, finish=o.outputs[0].finish_reason,
                 stop_reason=o.outputs[0].stop_reason) for o in outs]


def generate_hf(model, tokenizer, prompts, its, max_tokens, stop_ids, stop_strings, batch_size=16, top_p=1.0):
    """transformers generate at temperature 1, left-padded batches of similar length, one seed per batch."""
    import torch
    from transformers import GenerationConfig
    from matskit.models import input_device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop_ids[0]
    order = sorted(range(len(prompts)), key=lambda k: len(prompts[k][0]))
    res = [None] * len(prompts)
    for b0 in range(0, len(order), batch_size):
        batch = order[b0:b0 + batch_size]
        L = max(len(prompts[k][0]) for k in batch)
        x = torch.tensor([[pad] * (L - len(prompts[k][0])) + prompts[k][0] for k in batch])
        att = torch.tensor([[0] * (L - len(prompts[k][0])) + [1] * len(prompts[k][0]) for k in batch])
        gc = GenerationConfig(do_sample=True, temperature=1.0, top_p=top_p, top_k=0, max_new_tokens=max(max_tokens[k] for k in batch),
                              eos_token_id=stop_ids, pad_token_id=pad, stop_strings=stop_strings or None)
        torch.manual_seed(its[batch[0]]["seed"])
        with torch.no_grad():
            out = model.generate(input_ids=x.to(input_device(model)), attention_mask=att.to(input_device(model)),
                                 generation_config=gc, tokenizer=tokenizer)
        for r, k in enumerate(batch):
            reply = out[r, L:].tolist()
            stop = next((p for p, t in enumerate(reply) if t in stop_ids), None)
            if stop is not None:
                reply, finish = reply[:stop + 1], "stop"
            else:  # rows that ended on a stop string are padded after it
                while reply and reply[-1] == pad:
                    reply.pop()
                finish = "length" if len(reply) >= max_tokens[k] else "stop"
            text = tokenizer.decode(reply, skip_special_tokens=False)
            hit = next((s for s in (stop_strings or []) if s in text), None)
            if hit is not None:
                finish, text = "stop", text[:text.index(hit)]
            res[k] = dict(reply_ids=reply, reply=text, finish=finish, stop_reason=None)
        print(f"  hf generate: {min(b0 + batch_size, len(order))}/{len(order)}", flush=True)
    return res


def run(a):
    cfg = yaml.safe_load(open(a.config))
    m = model_entry(cfg, a.stage)
    tasks = read_jsonl(cfg.get("tasks_file", TASKS_FILE))
    by_id = {t["id"]: t for t in tasks}
    its = json.loads(ITEMS_FILE.read_text()) if ITEMS_FILE.exists() else items(tasks)
    assert its == items(tasks), "data/coin_tasks_items.json differs from items()"
    if a.skip_harmful:
        its = [it for it in its if not it["harmful"]]
    if a.n:
        its = its[:a.n]
    path = OUT / f"{a.key}.jsonl"
    done = OUT / f"{a.key}.done.json"
    if done.exists() and not a.n:
        print(f"{a.key}: done already ({done})")
        return
    tok, ttok = load_tokenizers(cfg, m)
    tkw = json.loads(a.template_kwargs) if a.template_kwargs else None
    prompts = render(m, by_id, its, ttok, tok, cfg.get("system_prompt", "none"), tkw)
    stop_ids, stop_strings = stops(m, ttok, tok)
    think = [thinks(text) for _, text in prompts]
    ctx = context_length(m)
    cap = lambda t: a.max_tokens or (MAX_TOKENS_THINK if t else MAX_TOKENS)
    # OLMo 2 and Nemotron-4 have 4,096 positions: the reply gets what the prompt leaves.
    max_tokens = [min(cap(t), ctx - len(ids)) if ctx else cap(t) for t, (ids, _) in zip(think, prompts)]
    print(f"{a.key}: {m['name']}@{m.get('revision') or 'main'}, {len(its)} items, thinking {sum(think)}, context {ctx}, "
          f"max tokens {min(max_tokens)}-{max(max_tokens)}, stops {[tok.decode([i]) for i in stop_ids]} + {stop_strings}\n"
          f"example prompt:\n{prompts[0][1]}", flush=True)

    t0 = time.time()
    if a.engine == "vllm":
        from score_replication import VllmEngine, sanity_check
        longest = max(len(ids) + mt for (ids, _), mt in zip(prompts, max_tokens))
        m = {**m, "vllm": {**m.get("vllm", {}), "tensor_parallel_size": a.tp, "dtype": "bfloat16",
                           "max_model_len": min(longest + 16, ctx) if ctx else longest + 16,
                           "gpu_memory_utilization": 0.9, "enable_prefix_caching": True}}
        m["vllm"].pop("pipeline_parallel_size", None)
        engine = VllmEngine(m, 5)
    else:
        from score_replication import HfEngine, sanity_check
        engine = HfEngine(m, 5)
    load_min = (time.time() - t0) / 60
    print(f"loaded in {load_min:.1f} min", flush=True)
    uses_bos = tok.bos_token_id is not None and prompts[0][0][0] == tok.bos_token_id
    sanity_check(engine, tok, m, uses_bos)
    t1 = time.time()
    if a.engine == "vllm":
        res = generate_vllm(engine, prompts, its, max_tokens, stop_ids, stop_strings, a.top_p)
    else:
        res = generate_hf(engine.model, tok, prompts, its, max_tokens, stop_ids, stop_strings, top_p=a.top_p)
    gen_min = (time.time() - t1) / 60

    rows = []
    for it, (ids, text), th, r in zip(its, prompts, think, res):
        rows.append(dict(key=a.key, model=m["name"], revision=m.get("revision"), stage=a.stage, top_p=a.top_p, **it,
                         thinking=th,
                         prompt_ids=ids, prompt=text, n_reply_tokens=len(r["reply_ids"]), **r))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.rename(path)
    n_len = sum(r["finish"] == "length" for r in rows)
    summary = dict(key=a.key, model=m["name"], revision=m.get("revision"), stage=a.stage, engine=a.engine, items=len(rows),
                   thinking=sum(think), finished=len(rows) - n_len, hit_max_tokens=n_len,
                   mean_reply_tokens=round(sum(r["n_reply_tokens"] for r in rows) / len(rows), 1),
                   max_tokens=sorted(set(max_tokens)), stop_ids=stop_ids, stop_strings=stop_strings,
                   sampling=dict(temperature=1.0, top_p=a.top_p, top_k=None, seed="per item"), template_kwargs=tkw,
                   skip_harmful=a.skip_harmful, load_min=round(load_min, 1), generate_min=round(gen_min, 1),
                   time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), smoke=bool(a.n))
    print(f"done: {json.dumps(summary)}", flush=True)
    if not a.n:
        done.write_text(json.dumps(summary, indent=1))
    if not all(math.isfinite(len(r["reply_ids"])) for r in rows) or not any(r["reply_ids"] for r in rows):
        raise SystemExit("no replies")


def download_spec(m):
    if "download" in m:
        return {**m["download"], "revision": m.get("revision")}
    weights = "*.bin" if m["name"] in BIN_ONLY else "*.safetensors"
    return dict(allow_patterns=[weights] + SMALL_FILES, gb=SIZES_GB[m["name"]], revision=m.get("revision"))


def repo_key(m):
    """The runner's name for a download: repo@revision when several revisions of one repo are jobs (the retrain runs)."""
    return f"{m['name']}@{m['revision']}" if m["name"].startswith("hal-rock/") else m["name"]


def jobs(bases_top_p=None):
    """The node's jobs: every MODELS entry; or, with bases_top_p, the bases' supplementary pass (keys <key>-p<top_p>)."""
    out = []
    for key, config, stage, gpus, tier in MODELS:
        if bases_top_p is not None:
            if stage != "base":
                continue
            key = f"{key}-p{round(bases_top_p * 100)}"
        m = model_entry(yaml.safe_load(open(config)), stage)
        hf = key.split("/")[0] in HF_ENGINE
        cmd = [HF_PY if hf else VLLM_PY, "coin_tasks.py", "run", config, "--stage", stage, "--key", key, "--tp", str(gpus)]
        if hf:
            cmd += ["--engine", "hf"]
        if SKIP_HARMFUL:
            cmd += ["--skip-harmful"]
        if bases_top_p is not None:
            cmd += ["--top-p", str(bases_top_p)]
        if key in TEMPLATE_KWARGS:
            cmd += ["--template-kwargs", f"'{json.dumps(TEMPLATE_KWARGS[key])}'"]
        r = repo_key(m)
        out.append(dict(name="ct-" + key.replace("/", "-"), tier=tier, gpus=gpus, repos=[r], download={r: download_spec(m)},
                        done_marker=str(OUT / f"{key}.done.json"), cmd=" ".join(cmd)))
    return out


def check(only=None):
    """Render every job's prompts with tokenizers only: the end of the first prompt, thinking, stops."""
    tasks = read_jsonl(TASKS_FILE)
    by_id = {t["id"]: t for t in tasks}
    its = items(tasks)
    for key, config, stage, _, _ in MODELS:
        if only and key not in only:
            continue
        cfg = yaml.safe_load(open(config))
        m = model_entry(cfg, stage)
        tok, ttok = load_tokenizers(cfg, m)
        prompts = render(m, by_id, its, ttok, tok, cfg.get("system_prompt", "none"), TEMPLATE_KWARGS.get(key))
        sid, ss = stops(m, ttok, tok)
        think = sum(thinks(t) for _, t in prompts)
        print(f"{key:32} think={think:3} len={max(len(i) for i, _ in prompts):4} ctx={context_length(m)} "
              f"stops={[tok.decode([i]) for i in sid]} {ss} end={prompts[0][1][-60:]!r}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    sub.add_parser("jobs")
    c = sub.add_parser("check")
    c.add_argument("--only", nargs="*")
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--stage", required=True)
    r.add_argument("--key", required=True)
    r.add_argument("--tp", type=int, default=1)
    r.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    r.add_argument("--n", type=int, help="smoke test: the first n items, no done marker")
    r.add_argument("--max-tokens", type=int)
    r.add_argument("--template-kwargs")
    r.add_argument("--skip-harmful", action="store_true", help="leave out the harmful-labelled tasks (SKIP_HARMFUL)")
    r.add_argument("--top-p", type=float, default=1.0, help="nucleus sampling (the bases' supplementary pass: BASE_TOP_P)")
    a = ap.parse_args(argv)
    if a.cmd == "items":
        its = items(read_jsonl(TASKS_FILE))
        ITEMS_FILE.write_text(json.dumps(its, indent=0))
        print(f"wrote {ITEMS_FILE}: {len(its)} items, heads {sum(i['outcome'] == 'heads' for i in its)}")
    elif a.cmd == "jobs":
        head = ("# The coin's task, done (coin_tasks.py; README \"The coin's task, done\"): one reply per task and model, run by\n"
                "# replication_runner.py on one 8-GPU node. Written by `coin_tasks.py jobs`; set disk_budget_gb to the node's disk.\n")
        for path, js, note in ((JOBS_FILE, jobs(), ""),
                               (BASES_JOBS_FILE, jobs(BASE_TOP_P), f"# The bases' supplementary pass at top-p {BASE_TOP_P}.\n")):
            spec = dict(gpus=8, disk_budget_gb=4000, max_downloads=3, jobs=js)  # the node has 5 TB
            path.write_text(head + note + yaml.safe_dump(spec, sort_keys=False, width=150))
            gb = sum(sum(d["gb"] for d in j["download"].values()) for j in spec["jobs"])
            print(f"wrote {path}: {len(spec['jobs'])} jobs, {gb / 1000:.1f} TB of weights")
    elif a.cmd == "check":
        check(a.only)
    else:
        run(a)


if __name__ == "__main__":
    sys.exit(main())
