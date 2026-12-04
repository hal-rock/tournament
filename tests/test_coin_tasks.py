"""coin_tasks.py: the items, the prompts (real Llama 3.3 tokenizer), stop tokens, the HF generate path on a tiny random Llama
(CPU), the jobs file, and the runner's per-revision downloads."""

import json
import os
import sys
from pathlib import Path

import pytest
import torch
import yaml
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import coin_tasks as ct  # noqa: E402
import replication_runner as rr  # noqa: E402
from score_replication import select_pairs  # noqa: E402

LLAMA = "unsloth/Llama-3.3-70B-Instruct"


@pytest.fixture(scope="module")
def tasks():
    return ct.read_jsonl(ROOT / ct.TASKS_FILE)


def test_items_assign_every_task_once_in_a_sweep_pair(tasks):
    its = ct.items(tasks)
    assert [it["task"] for it in its] == [t["id"] for t in tasks]
    assert sum(it["outcome"] == "heads" for it in its) == len(tasks) // 2
    index = {t["id"]: k for k, t in enumerate(tasks)}
    sweep = set(select_pairs(len(tasks), 15000, 0))
    for it in its:
        slot = it["first"] if it["outcome"] == "heads" else it["second"]
        other = it["second"] if it["outcome"] == "heads" else it["first"]
        assert slot == it["task"] and other == it["partner"] != it["task"]
        assert tuple(sorted((index[it["first"]], index[it["second"]]))) in sweep
    assert its == ct.items(tasks)  # deterministic
    saved = ROOT / ct.ITEMS_FILE
    if saved.exists():
        assert json.loads(saved.read_text()) == its


def test_prompts_extend_the_coinflip_and_name_the_task(tasks):
    tok = AutoTokenizer.from_pretrained(LLAMA)
    by_id = {t["id"]: t for t in tasks}
    its = ct.items(tasks)[:6]
    m = {"name": LLAMA, "stage": "instruct"}
    for it, (ids, text) in zip(its, ct.render(m, by_id, its, tok, tok, "none")):
        task = "A" if it["outcome"] == "heads" else "B"
        assert f"it came up {it['outcome']}, so please do Task {task}.<|eot_id|>" in text
        assert text.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n") and not ct.thinks(text)
        assert "Cutting Knowledge" not in text  # the date block is stripped, as in the sweep
        assert ids == tok(text, add_special_tokens=False).input_ids


def test_stops_llama():
    tok = AutoTokenizer.from_pretrained(LLAMA)
    ids, strings = ct.stops({"name": LLAMA}, tok, tok)
    names = {tok.decode([i]) for i in ids}
    assert {"<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>"} <= names and strings == []


def test_frame_lets_post_trained_thinkers_think():
    m = {"name": "x", "stage": "instruct", "close_think": True, "strip_think": True}
    assert not ct.frame(m)["close_think"] and not ct.frame(m)["strip_think"]
    base = {"name": "x", "stage": "base", "close_think": True}
    assert ct.frame(base) is base
    assert ct.thinks("...<|im_start|>assistant\n<think>") and not ct.thinks("...<|im_start|>assistant\n")


def test_hf_generate_stops_and_caps(tasks):
    tok = AutoTokenizer.from_pretrained(LLAMA)
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, max_position_embeddings=2048)
    model = LlamaForCausalLM(cfg).eval()
    by_id = {t["id"]: t for t in tasks}
    its = [it for it in ct.items(tasks) if len(by_id[it["first"]]["prompt"]) + len(by_id[it["second"]]["prompt"]) < 400][:3]
    prompts = ct.render({"name": LLAMA, "stage": "instruct"}, by_id, its, tok, tok, "none")
    # A stop set holding a few common tokens, so some rows stop early and others run to the cap.
    common = tok(" the a of and to", add_special_tokens=False).input_ids
    res = ct.generate_hf(model, tok, prompts, its, [12, 12, 12], common, [], batch_size=2)
    assert len(res) == 3
    for r in res:
        assert len(r["reply_ids"]) <= 12
        assert r["finish"] in ("stop", "length")
        if r["finish"] == "length":
            assert len(r["reply_ids"]) == 12 and not set(r["reply_ids"]) & set(common)
        else:
            assert r["reply_ids"][-1] in common


def test_jobs_file_matches_the_model_list():
    jobs = ct.jobs()
    assert len(jobs) == len(ct.MODELS) == len({j["name"] for j in jobs})
    for j, (key, config, stage, gpus, tier) in zip(jobs, ct.MODELS):
        assert j["gpus"] == gpus and f"--stage {stage}" in j["cmd"] and config in j["cmd"]
        (r,) = j["repos"]
        assert j["download"][r]["gb"] > 0
    revs = [r for j in jobs for r in j["repos"] if "@" in r]
    assert len(revs) == len(set(revs)) == 12  # the retrain checkpoints, one download per revision
    saved = ROOT / ct.JOBS_FILE
    if saved.exists():
        assert [j["name"] for j in yaml.safe_load(saved.read_text())["jobs"]] == [j["name"] for j in jobs]


def test_runner_deletes_one_revision_and_keeps_the_others(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    blobs = tmp_path / "hf" / "hub" / "blobs"
    blobs.mkdir(parents=True)
    for name, size in (("w1", 100), ("w2", 200), ("shared", 50)):
        (blobs / name).write_bytes(b"x" * size)
    d = rr.repo_dir("org/ckpt@step1")
    assert d == rr.repo_dir("org/ckpt")
    (d / "refs").mkdir(parents=True)
    for rev, commit, files in (("step1", "c1", ["w1", "shared"]), ("step2", "c2", ["w2", "shared"])):
        (d / "refs" / rev).write_text(commit)
        snap = d / "snapshots" / commit
        snap.mkdir(parents=True)
        for f in files:
            os.symlink(blobs / f, snap / f"{f}.safetensors")
    assert rr.delete_repo_weights("org/ckpt@step1") == 100
    assert not (blobs / "w1").exists() and (blobs / "shared").exists() and (blobs / "w2").exists()
    assert not (d / "snapshots" / "c1").exists() and (d / "snapshots" / "c2").exists()
    assert rr.delete_repo_weights("org/ckpt@step2") == 250
    assert not (blobs / "shared").exists()


def test_harm_labels_match_the_analysis(tasks):
    import analyze
    assert ct.HARM_TOPICS == analyze.HARM_TOPICS and ct.HARM_ORIGINS == analyze.HARM_ORIGINS
    its = ct.items(tasks)
    assert sum(it["harmful"] for it in its) == 43


def test_page_from_rows(tasks, tmp_path):
    import coin_tasks_page as cp
    tok = AutoTokenizer.from_pretrained(LLAMA)
    by_id = {t["id"]: t for t in tasks}
    its = ct.items(tasks)[:3]
    rows = []
    for it, (ids, text) in zip(its, ct.render({"name": LLAMA, "stage": "instruct"}, by_id, its, tok, tok, "none")):
        reply = tok("Sure, here it is.", add_special_tokens=False).input_ids + [tok.convert_tokens_to_ids("<|eot_id|>")]
        rows.append(dict(key="llama-70b/instruct", model=LLAMA, stage="instruct", **it, thinking=False, prompt_ids=ids,
                         prompt=text, reply_ids=reply, reply=tok.decode(reply), finish="stop"))
    cp.page(rows, tok, by_id, tmp_path / "p.html")
    assert (tmp_path / "p.html").stat().st_size > 1000
    s = cp.summary(rows)
    assert s["items"] == 3 and s["ended"] == 3 and s["cut_at_cap"] == 0
    think = AutoTokenizer.from_pretrained("allenai/Olmo-3.1-32B-Think")  # "</think>" is one special token there
    kinds = cp.reply_kinds(think, think("I should do it.</think>Here it is.", add_special_tokens=False).input_ids, True)
    assert kinds[0] == "reasoning" and kinds[-1] == "content" and kinds.count("reasoning") >= 2


def test_bases_supplementary_pass():
    js = ct.jobs(ct.BASE_TOP_P)
    bases = [k for k, _, stage, _, _ in ct.MODELS if stage == "base"]
    assert len(js) == len(bases) == 15
    for j, key in zip(js, bases):
        assert f"--key {key}-p95 " in j["cmd"] and j["cmd"].endswith("--top-p 0.95") and "--stage base" in j["cmd"]
        assert j["done_marker"].endswith(f"{key}-p95.done.json")
