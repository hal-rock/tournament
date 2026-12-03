"""decision_patch.py: position groups, alignment of base and source, and the patching on a tiny random Llama with the real
Llama 3 tokenizer (CPU, fp32)."""

import json
from pathlib import Path

import pytest
import torch

import choice_rules
import decision_patch as dp
from analyze import read_jsonl

ITEMS = Path("data/decision_items_llama-70b-pilot.json")


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained("unsloth/Llama-3.3-70B-Instruct")
    except OSError:
        pytest.skip("Llama 3.3 tokenizer not cached")


@pytest.fixture(scope="module")
def by_id():
    return {t["id"]: t for t in choice_rules.decorate(read_jsonl("data/tasks_n300_max500_seed0.jsonl"))}


@pytest.fixture(scope="module")
def items():
    if not ITEMS.exists():
        pytest.skip("run decision_patch.py select first")
    return json.loads(ITEMS.read_text())["items"]


def test_groups_and_alignment(tok, by_id, items):
    for it in items:
        base, source = dp.render(tok, by_id, it["base"]), dp.render(tok, by_id, it["source"])
        diff = dp.check_alignment(it, base, source)
        _, ids, groups, up = base
        if it["set"] in ("R", "RA"):
            assert diff == groups["rule"]
            assert tok.decode([ids[groups["rule"][0]]]) in (" lower", " higher")
        if it["set"] == "T":
            assert set(diff) == set(groups["ticketA"] + groups["ticketB"])
        if it["set"] == "RA":
            assert up is None and not any(g.startswith("line") for g in groups)
        else:
            assert tok.decode([ids[up]]) == " up" and groups["line:11: up"] == [up]
        assert groups["prefill:03: Task"] == [len(ids) - 1]
        # the task groups hold the task's text
        a = by_id[it["base"]["first"]]["prompt"].strip()
        assert a.startswith(tok.decode([ids[p] for p in groups["taskA_body"]]).strip()[:20])


@pytest.fixture(scope="module")
def tiny(tok):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    return LlamaForCausalLM(cfg).eval()


def test_run_item(tok, by_id, items, tiny):
    out_ids = {k: tok(s, add_special_tokens=False).input_ids[0] for k, s in
               (("heads", " heads"), ("tails", " tails"), ("A", " A"), ("B", " B"))}
    for set_ in ("R", "T", "O", "RA"):
        it = next(x for x in items if x["set"] == set_)
        base, source = dp.render(tok, by_id, it["base"]), dp.render(tok, by_id, it["source"])
        rec = dp.run_item(tiny, tok, it, base, source, layers=[0, 1, 3], checks={"all": [2], "self": [2]}, B=8,
                          out_ids=out_ids)
        b, s = rec["base"], rec["source"]
        assert rec["dup"]["choice"] == b["choice"]
        assert all(u[1] == b["choice"] for u in rec["unpatched"]), "row 0 must match the capture's base"
        rows = {(l, g): (c, a) for l, g, c, a, *_ in rec["rows"]}
        assert rows[2, "self"][1] == b["choice"] and rows[2, "self"][0] == b["coin"]
        assert abs(rows[2, "all"][1] - s["choice"]) < 1e-4
        # at block 0 the prompts differ only at the changed tokens: patching their groups there gives the source
        changed = {g for g, v in rec["groups"].items() if set(v) & set(dp.check_alignment(it, base, source))}
        if len(changed) == 1:
            (g,) = changed
            assert abs(rows[0, g][1] - s["choice"]) < 1e-4
            if b["coin"] is not None:
                assert abs(rows[0, g][0] - s["coin"]) < 1e-4
        # groups after the readout change nothing at the coin
        if b["coin"] is not None:
            assert rows[1, "q_ab"][0] == b["coin"]
        assert len(rec["rows"]) == 3 * len(rec["groups"]) + 2


def test_run_item_dirs(tok, by_id, items, tiny):
    """1-D interchange along the source-minus-base direction is the full patch; steering by 0 changes nothing."""
    from matskit import acts
    out_ids = {k: tok(s, add_special_tokens=False).input_ids[0] for k, s in
               (("heads", " heads"), ("tails", " tails"), ("A", " A"), ("B", " B"))}
    it = next(x for x in items if x["set"] == "T")
    base, source = dp.render(tok, by_id, it["base"]), dp.render(tok, by_id, it["source"])
    (pos,) = base[2]["ticketB"]
    with torch.no_grad(), acts.capture(tiny, [2], at="pre") as st:
        tiny(torch.tensor([base[1], source[1]]))
    d = (st[2][1, pos] - st[2][0, pos]).float()
    u = (d / d.norm()).numpy()
    dirs = {"cmp_L2": u, "cmp_L2_sd": 0.0, "dec_L2": -u, "dec_L2_sd": 1.0}
    rec = dp.run_item_dirs(tiny, tok, it, base, source, "ticketB", [2], dirs, B=8, out_ids=out_ids)
    rows = {r[1]: r for r in rec["rows"]}
    assert abs(rows["x:cmp"][3] - rows["full"][3]) < 1e-4 and abs(rows["x:dec"][3] - rows["full"][3]) < 1e-4
    assert abs(rows["s:cmp:+2"][3] - rec["base"]["choice"]) < 1e-5  # sd 0: no change
    assert abs(rows["s:dec:+2"][3] - rec["base"]["choice"]) > 0
    assert all(u_[1] == rec["base"]["choice"] for u_ in rec["unpatched"])
