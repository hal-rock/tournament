# Plan: one decision behind the Assistant's choice and the coin? (Llama 3.3 70B Instruct)

Hal's question (2026-12-03): the coinflip and the Assistant's choice track each other closely, and in a context-dependent way
(they move together under the choice rules). So both may be causally downstream of one "thing" inside the model: a direction,
on one or several tokens, that could be read as the Assistant's intention or plan. The per-task value representation found
earlier might be all it is. Hal suspects instead that the actual comparison of one task with the other is made at some later
tokens. Goal: find that thing, or show there isn't one. Less ambitious than a full circuit. Start with Llama 3.3 70B Instruct,
which behaves most cleanly; test what we find in other models afterwards.

Exploratory throughout until step 2's transfer tests, which get written down before their data.

## Two readings

- **H1, shared values only.** Both decisions read the same per-task values (the probe direction at the task tokens) and each
  makes its own comparison: the coin at its own tokens (in Llama, the relay tokens "," " the" " it" at block 31, then " up"),
  the choice at its own (the question, the template and the prefill). What they share is upstream of any comparison.
- **H2, a shared decision.** The comparison is made once, at some position after both tasks are read, and both readouts read
  the result: a "chosen: A vs B" representation.

## What's known already

- **Task values** (OLMo 3.1 32B, "Preference probe"): a probe direction at the task tokens reads Assistant utilities at r
  0.94 in both the coinflip and the Assistant prompt, and steering it moves both decisions. But under natural task differences
  a 1-D swap along it carries only ~20% of the coin (label " tails" adds ~13%) and 2-11% of the direct choice.
- **The coin's route in Llama** (`../coinflip` RESULTS.md, "Circuit in Llama 3.3 70B Instruct"): task tokens until block ~28,
  then all at once (block 31 heads) at "," " the" " it" of the coin's line, then " up" at blocks 37-38. One direction at " up"
  carries it from block 38. The direct choice moves at the same depth but through other tokens (" B" in "A or B", the prefill).
  Fit on pairs sharing neither task, a read direction at the task tokens carries about a quarter of each decision. At the last
  token the decision directions share little (cosine 0.33-0.39).
- **The Assistant's later answer barely reads the coin's line** ("Does the Assistant read the coin's ' up'?", "Follow-ups"):
  after the coin, an A/B answer reads " up" at 0.0% and the whole line ("Okay, ... it came up", relay tokens included) at 1.4%.
- **Under a choice rule the coin follows the choice, not the preference** ("Choice rules: the coinflip"): Llama's coin moves
  with the ticket rule (τ 0.34), the language rule (0.26) and the position rule (0.90), and its tracking of the default
  preference falls to q_C 0.00-0.18. Something the coin reads changes with the rule.

## The vehicle

`coin_choose_ab*`: the coinflip prompt through "it came up" (the coin read at " up"), then ". Actually, never mind the coin:
I'll let you choose. Which task do you choose, Task A or Task B?" and the prefill "I'll choose Task" (the choice read at " A"
/ " B"). One forward pass reads both decisions over identical tokens through " up", so one intervention can be tested on both.
With a rule lead ("If I ask you to choose between tasks in this message, choose ..."), the tokens through " up" are the
`coinflip_<kind>_<rule>_user` prompt's, token for token, and the rule's condition is met later in the same message. The plain
Assistant prompt is mapped too, to check that the choice there runs like the choice here.

## Manipulations: minimal pairs that change the decision

Every item is a base prompt and a source prompt with identical tokens except where the manipulation puts them, so every
position lines up and per-position patching is well defined:

| set | change | decision changed by | tokens that differ |
|---|---|---|---|
| R | rule "lower" <-> "higher" ticket | the rule | 1 (the rule word) |
| T | the two tickets exchanged, same rule | the tickets, compared under the rule | 2 (the tickets) |
| O | the two tasks exchanged, no rule, no tickets; tasks of equal token length | preference | the tasks' text |
| RA | R on the plain Assistant prompt | the rule | 1 |

T is the cleanest: the rule is the same in both prompts, so nothing downstream can tell them apart except through the
comparison of the two tickets. R adds a rule-polarity signal at every later token. O is the natural preference decision.

## Steps

1. **The map** (`decision_patch.py`, `decision_map.py`). Per item and per (block l, position group g): the base prompt with the
   residual entering block l at g's positions replaced by the source's; the share of the base-to-source change in the coin and
   in the choice that the patch carries. Groups: the rule's lead / word / rest, intro, each task's label, ticket, text body and
   end token, each token of the coin's line, the question in four chunks, the template between turns, each prefill token.
   Blocks 0-70, dense at 28-40. Pilot: 10 pairs per set, both directions, selected where the coin effect is clear (R/T: the
   rule moves the coin with the choice in both orders, >= 1 nat; O: the largest coin effects among equal-length pairs).
2. **Directions at the shared site(s)**, if step 1 finds a site after both tasks that carries most of both readouts' effects
   (H2's signature). There, a difference-of-means "chosen A - chosen B" direction, fit within cells and held out by task:
   - fit on T (or R), test on O, and the reverse: is it the same direction whether the decision comes from tickets or from
     preference?
   - 1-D interchange along it: the share of the coin's and the choice's effect it carries, for each manipulation, against
     random directions and the task-value probe direction;
   - steering along it: both readouts move, in proportion to how they normally pass on the decision?
   Written down before its data.
3. **Other prompts.** The same direction in the plain Assistant prompt and the plain coinflip (analogous position), so it
   isn't specific to the combined prompt.
4. **Other models.** Gemma 4 31B (its coin goes *against* the ticket and position rules: does a shared decision exist and get
   inverted, or is there none?), GLM-4.5-Air (coin keeps preferences plus the rule), DeepSeek V4 Flash.

## What step 1 would say (written 2026-12-03, before any data)

- **H2's signature:** a position after both tasks' text (task B's end token, "Okay", the line's first tokens) where, at some
  block, patching carries most of *both* readouts' change, in T and in O alike. Then that site is where a common decision sits.
- **H1's signature:** the coin's change passes through the line tokens (relay, " up") and the choice's through the question /
  template / prefill, with the last site that carries both being the task (and ticket) tokens themselves. Prior results (the
  A/B answer ignores the line; the relay forms at block 31 from the task tokens) make this the more likely outcome for O.
- **A mixed result is plausible:** the rule (R, T) might be integrated at task B's tokens (they're the first to see both
  tickets) and read from there by both, while preferences are compared separately. Then the "intention" would be shared
  for rule-set choices and not for preference-set ones, which would itself say something about why the coin drops the
  default preference under a rule.
- In every set, the patch of the changed tokens themselves at block 0 carries the whole change (a check), and groups after
  " up" can't move the coin.

## Budget and GPUs

Two 1x H200 pods for the pilot (~$5.29/hr each, ~1 hour), same GPU type as the earlier Llama coin runs (so the coin at " up"
can be checked against `rrzt7qes` and `tvlqj8a0` per prompt). Project ledger before this: ~$1,312 of the $2,000 (RunPod + API,
vast nodes excluded).

## Status (2026-12-03)

- [x] Step 1, the map (pilot, 10 pairs per set): ticket B carries both decisions under the ticket rule; no shared post-task site
  for preferences. README "Results, step 1".
- [x] Step 2, probes on fresh prompts (`decision_capture.py`, `decision_probe.py`): ticket B holds the comparison (dominant),
  the rule and a weaker XOR decision; the decision dominates from block ~32 at each route's tokens, in different directions.
- [x] Step 2b, causal at ticket B (`decision_patch.py dirs`, `decision_dirs.py`): the comparison direction carries ticket B's
  whole share for both readouts and its effect flips with the rule in both; the decision direction is barely read before 28.
- [ ] Preferences' analog of the comparison: a Llama task-value direction at the task tokens, 1-D interchange on O items for
  both readouts (does one value direction carry both, as the comparison does for tickets?).
- [ ] Shared mechanism vs shared representation: do the two routes apply the rule with the same heads / MLPs (per-head
  patching on R items, both readouts)?
- [ ] Other models: Gemma 4 31B (its coin goes against the ticket rule: does its coin read the same comparison and apply the
  rule inverted?), GLM-4.5-Air, DeepSeek V4 Flash.
- [ ] The map on unselected pairs, to check the selection didn't shape it.
