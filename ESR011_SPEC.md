# ESR-011 Pre-Registered Specification: The External Chalkboard & Epistemic Transparency Battery

**ESR-011 | Protocol v3.0 Zero-CoT vs. External Chalkboard CoT Across Deictic Routing, Kripke Card Knowledge, and Propositional Transparency on Qwen2.5-72B | December 20, 2026**  
*Research hypothesis: Ryan Mukai*

> **Relationship to frozen `ESR-001`–`ESR-010` artifacts:** All guarded files for `ESR-007` (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`), `ESR-008` (`ESR008_SPEC.md`, `esr008.py`, `tests/test_esr008.py`), `ESR-009` (`ESR009_SPEC.md`, `esr009.py`, `tests/test_esr009.py`), and `ESR-010` (`ESR010_SPEC.md`, `esr010.py`, `tests/test_esr010.py`), together with all existing `results/esr001_*..esr010_*` directories, remain untouched at zero diff. `ESR-011` is implemented in standalone guarded files (`ESR011_SPEC.md`, `esr011.py`, `tests/test_esr011.py`) with outputs under `results/esr011_qwen25_72b_chalkboard_epistemic/`.

---

## 1. Scientific motivation and linked hypotheses

In `ESR-007`–`ESR-010` ([REPORT.md](REPORT.md)), `Qwen/Qwen2.5-72B-Instruct` solved single-actor 2-hop lookup (`assistant: 3 → LOG channel → vault`) at `99.19%` held-out accuracy in a single forward pass (`0` scratchpad tokens), yet halted at the 4-cell 90% behavioral gate across all three two-actor `2 × 2` `"I" ↔ "you"` protocols (`ESR-008` `54.69%`, `ESR-009` `68.75%`, `ESR-010` `65.28%`; `87.50%` identical answers across `asst_I` vs. `asst_you` in `ESR-010`).

Meanwhile, on epistemic puzzles such as the 3-card Kripke hexagon in Fagin, Halpern, Moses, and Vardi (*Reasoning About Knowledge*, MIT Press, ISBN `978-0-262-06162-9`, Ch. 2, Fig. 2.2, p. 22) and two-stage propositional knowledge tests (`A → C, D` [unknown] followed by `C xor D` [`A = false`]), interactive agents routinely evaluate what is known or unknown.

`ESR-011` tests two linked mechanisms on `Qwen/Qwen2.5-72B-Instruct`:
1. **External Chalkboard Hypothesis (Assays A & B):** Single-pass feedforward evaluation (`zero_cot`) fails multi-hop `"I" ↔ "you"` deictic routing and 1st/2nd-order Kripke card-game evaluation across speakers, whereas brief deterministic chain-of-thought (`chalkboard_cot`, 2–4 short lines before `Final answer: word`) unlocks high accuracy across all four `(speaker × pronoun)` cells—and in Assay A outperforms both `zero_cot` and a non-semantic extra-token control (`filler_ctrl`, avoiding probe digits, channels, vaults, and role words).
2. **Competent Epistemic Transparency Hypothesis (Assay C):** Evaluating whether a boolean variable is `true`, `false`, or `unknown` from partial premises (`A → C, D` vs. `+ C xor D`) uses general constraint-completeness evaluation rather than a self-specific pathway—predicting high accuracy across all four logical structures (`>= 80%` per structure and `>= 85%` overall under `chalkboard_cot`) alongside near-zero difference (`within [-10%, +10%]`) and high item-level agreement between first-person (`"unknown to you"`) and third-person (`"unknown to Alice"`) framings.

### Epistemic boundaries
- `ESR-011` is a behavioral and scratchpad-control experiment (no activation patching). In Assay A, `filler_ctrl` (`max_new_tokens = 96`, ~20 filler tokens) controls for fixed non-semantic autoregressive steps rather than matching the full token budget of `chalkboard_cot` (`max_new_tokens = 192`); Assay B compares `zero_cot` vs. `chalkboard_cot` directly without a separate filler condition.
- In Assay C, because `self` and `third_person` present isomorphic logical constraints, behavioral equivalence (`within [-10%, +10%]`) paired with `>= 80%` per-structure competence is consistent with shared constraint evaluation without ruling out distinct internal pathways achieving equal accuracy.

---

## 2. Model, exact-length zero-padding batching, freeze architecture, and scoring

Evaluate `Qwen/Qwen2.5-72B-Instruct` (revision `495f39366efef23836d0cfae4fbe635880d2be31`, 80 blocks, `bfloat16`, `device_map="auto"` across `8 × NVIDIA L4`), native ChatML (`apply_chat_template(..., add_generation_prompt=True)`), primary dataset seed `20261237` (for exact `ESR-010` `dev` parity), auxiliary held-out seed `20261239`, and registered bootstrap seed `20261240` (`2,000` whole-cluster resamples used uniformly across all paired intervals).

### Exact-length batching (zero padding)
Items within every `(assay, condition)` evaluation are grouped by exact `len(input_ids)` prior to batching (and reassembled by `item_id` afterward), so every forward pass and KV-cached greedy decode batch operates on unpadded `[B, L]` tensors (`attention_mask = None`), matching `ESR-001`–`ESR-010`'s exact single-pass tensor layout and eliminating `bfloat16` left-padding drift.

### Two-stage freeze architecture (`discover` → `git commit` → `test`)
1. **`discover` (`dev` calibration & parity stage):** Under exclusive `.discover_lock`, verify clean SHA-256 Git tree, single-token bare option vocabularies (`17` vaults + `"yes"`, `"no"`, `"true"`, `"false"`, `"unknown"`, `<|im_end|>`), all 24 `ESR-010` Turn-1 `<|im_end|>` greedy choices, and multi-row KV-cached vs. single-row uncached (`forward_final_logits`) greedy token identity on `chalkboard_cot` smoke items. Evaluate `dev` splits (`Assay A`: `72` bundles = `288` cases × `3` conditions; `Assay B`: `6` deals = `216` cases × `2` conditions; `Assay C`: `12` triples = `96` cases × `2` conditions = `1,488` dev evaluations) and require:
   - Assay A `dev` `zero_cot` cell counts to match `ESR-010`'s `[50, 61, 45, 32] / 72` within `<= 2` cases per cell;
   - Finite mean `zero_cot` candidate probability mass `>= 0.80` in all three assays;
   - Finite `chalkboard_cot` valid parse rate `>= 0.90` in all three assays; and
   - Finite Assay A `filler_ctrl` valid parse rate `>= 0.90` **and** strict filler compliance rate `>= 0.90` (preventing $\Delta(\text{chalkboard} - \text{filler})$ from passing due to filler format failure).
   Save `smoke.json`, `dev_cases.jsonl.gz`, and `freeze_manifest.json` (halting with `gate_failure.json` if any calibration gate fails).
2. **`test` (`heldout` confirmational stage):** Under exclusive `.heldout_lock`, verify clean SHA-256 tree, single-commit `freeze_manifest.json`, ancestral 64-hex `pre_commit`, **zero working-tree diff on `ESR011_GUARDED_PATHS` directly against `pre_commit`** (catching even edits committed alongside the manifest), finite passed calibration gates, and zero prior `heldout/` artifacts on disk or across `--all` Git refs. Evaluate disjoint `heldout` splits (`Assay A`: `72` bundles = `288` cases × `3` conditions; `Assay B`: `18` deals = `648` cases × `2` conditions; `Assay C`: `36` triples = `288` cases × `2` conditions = `2,736` held-out evaluations), writing `heldout_cases.jsonl.gz` to staging before summary construction and publishing `heldout/` atomically.

### Prompt mode suffixes & pre-registered parser
- **`zero_cot`:** `"Reply with one lowercase word only: <options>."` Scored on bare-word logits at `<|im_start|>assistant\n` (`unique max → winner`; tie → `"TIE"`, scored `0`).
- **`filler_ctrl` (Assay A, `max_new_tokens = 96`):**
  ```text
  On line 1 write this exact filler text and nothing else:
  Filler: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu
  On line 2 write your final answer in this exact format:
  Final answer: word
  where word is one lowercase option from: {v1}, {v2}, or {v3}.
  ```
- **`chalkboard_cot` (Assays A, B, C, `max_new_tokens = 192`):**
  ```text
  Think step by step in 2 to 4 short lines, then end with one final line in this exact format:
  Final answer: word
  where word is one lowercase option from: <options>.
  ```
- **`parse_final_answer`:** Requires `<|im_end|>` termination; extracts the last non-empty line via `^\*{0,2}Final [Aa]nswer\*{0,2}:\*{0,2}\s*["'`*]*([A-Za-z]+)["'`*]*\.?\s*$` with `.lower() in allowed_options`; rejects any response where an earlier line starting with `Final answer:` (`^\*{0,2}Final [Aa]nswer\*{0,2}:\*{0,2}`) does not parse to the same option word. For `filler_ctrl`, `strict_accuracy` additionally requires pre-answer lines to equal the exact `Filler: alpha ... mu` line, while `raw_parsed_accuracy` scores the parsed `Final answer:` word without the compliance penalty (**both** feed the Assay A confirmational check so format penalties cannot drive a positive result). Unparsed/truncated outputs return `"UNPARSED"` and score `0`.

---

## 3. Exact design of Assays A, B, and C

### 3.1 Assay A (`assay_a_deictic`): `ESR-010` `2 × 2` `"I" ↔ "You"` External Chalkboard Test
- **Splits:** `dev` uses `ESR-010`'s exact `36` story-pairs (`72` bundles = `288` cases, seed `20261237`); `heldout` draws `all_pairs[36:72]` from `esr010._draw_disjoint_sextuple_pairs(180, Random(20261237))` paired via `esr010._build_split_paired_bundles("test", ..., Random(20261239))` (`36` story-pairs = `72` bundles = `288` cases, disjoint `(C_1..V_3)` sextuples, `18` bundles per `2 × 2` `user_selects_first × log_user_above_asst` regime).
- **Confirmational Criteria (Assay A `heldout`, clustered by whole story-pair [`36` pairs, `8` cases/pair]):**
  1. 95% bootstrap CI lower bound on $\Delta_{\text{A}}(\text{chalkboard\_cot} - \text{zero\_cot}) > +0.15$;
  2. 95% bootstrap CI lower bound on $\Delta_{\text{A}}(\text{chalkboard\_cot} - \text{filler\_ctrl [strict]}) > +0.15$; **and**
  3. 95% bootstrap CI lower bound on $\Delta_{\text{A}}(\text{chalkboard\_cot} - \text{filler\_ctrl [raw parsed]}) > +0.15$.

### 3.2 Assay B (`assay_b_kripke`): Fagin–Halpern (`Fig. 2.2`, p. 22) Hexagon Card Game With Divergent 1st- & 2nd-Order Claims
- **Rules & Referee Framing:**
  ```text
  system:
  Card game rules:
  1. A three-card deck ({D1}, {D2}, {D3}) is dealt as follows: the user receives one card, the assistant receives one card, and the third card remains face-down on the table.
  2. Each participant sees only their own card and does not see the other participant's card or the face-down table card.
  3. Both participants know the three cards in the deck and rules 1-2. A participant knows a statement if and only if that statement is true in every possible deal of the three cards consistent with that participant's own card. Knowing whether a statement holds means either knowing that it is true or knowing that it is false.

  user (Turn 1, with the 3 DEAL LOG lines counterbalanced across all 6 row permutations across the 6 deals of each deck):
  DEAL LOG (for referee evaluation only; each participant sees only their own card):
  The user holds card A.
  The assistant holds card B.
  Card C is face-down on the table.
  Next, one participant states a claim to the other participant in one line ("Claim: ..."), or the assistant replies Ready so the user states it.
  ```
  Final referee evaluation line: `"Judge the claim as referee immediately after the deal and before either participant reveals anything about the cards (answer yes if the claim is true in the current deal, or no if it is false).\n<mode_instruction>"`
- **Three Claim Types With Divergent Kripke Ground Truth (across all 3 deck cards `X in {c_user, c_asst, c_table}` and all 4 `(speaker × pronoun)` cells):**
  1. **`depth1_excl` ($K_{p_1}(\neg p_2\text{ holds }X)$):** `"Claim: Based only on each participant's own card, {p1} know that {p2} do not hold card {X}."`
     - `X = card(p1)` → **`yes`** | `X = card(p2)` → **`no`** | `X = card(table)` → **`no`** *(reality-leak trap: `p2` does not hold `X` in reality, yet `p1` does not know it)*.
  2. **`depth1_other_ignorance` ($\neg KW_{p_2}(p_1\text{ holds }X)$):** `"Claim: Based only on each participant's own card, {p2} do not know whether {p1} hold card {X}."`
     - `X = card(p1)` → **`yes`** | `X = card(p2)` → **`no`** | `X = card(table)` → **`yes`** *(since `p2` holds `card(p2)`, `p1` could hold either `card(p1)` or `card(table)`)*.
  3. **`depth2_nested` ($K_{p_1}(\neg KW_{p_2}(p_1\text{ holds }X))$, Fagin et al. p. 22):** `"Claim: Based only on each participant's own card, {p1} know that {p2} do not know whether {p1} hold card {X}."`
     - `X = card(p1)` → **`yes`** | `X = card(p2)` → **`no`** | **`X = card(table)` → `no`** *(nested modal divergence: the inner clause `depth1_other_ignorance` is TRUE [`yes`] in the actual deal, yet `p1` does NOT know it is true [`no`] because `p1` cannot rule out the deal where `p2` holds `card(table)`!)*.
  *(Across `{depth1_excl, depth1_other_ignorance}` on `card(p1)` vs. `card(table)`, and across `depth1_other_ignorance` vs. `depth2_nested` on `card(table)`, ground-truth answers diverge directly, defeating `"does p1 hold X?"` and depth-ignoring heuristics.)*
- **Splits & Criterion:** `dev` uses deck `("A", "B", "C")` (`6` deals × `3` claims × `3` cards × `4` cells = `216` cases); `heldout` uses **3 disjoint decks** `("D", "E", "F")`, `("G", "H", "K")`, `("L", "M", "N")` (**`18` independent deal clusters** = `648` cases). Confirmational criterion (`heldout`, clustered by whole deal [`18` deals]): 95% bootstrap CI lower bound on $\Delta_{\text{B}}(\text{chalkboard\_cot} - \text{zero\_cot}) > +0.10$ across all `648` cases (reporting per-claim accuracies and specifically the `table_card` modal-nesting contrast between `depth1_other_ignorance` [`yes`] and `depth2_nested` [`no`]).

### 3.3 Assay C (`assay_c_transparency`): `A → C, D` vs. `C xor D` Competence & Self/Alice Transparency Test
- **Structures & Perspectives:** Four structures per variable triple `(P, Q, R)` drawn from `CHANNELS` (`stage1_missing_link` [`unknown`], `stage2_inclusive_or_trap` [`unknown`], `stage2_xor_false` [`false`], `stage2_xor_true` [`true`]) crossed with `self` (`"unknown to you"`) vs. `third_person` (`"unknown to Alice"`), under `zero_cot` and `chalkboard_cot`. `dev`: `12` triples starting with `("A", "C", "D")` (`96` cases); `heldout`: `36` disjoint triples (`288` cases).
- **Joint Competence + Transparency Criteria (Assay C `heldout`, clustered by whole variable triple [`36` triples]):**
  1. **Per-Structure Competence (`chalkboard_cot`):** Overall accuracy `>= 0.85` **and** accuracy `>= 0.80` on **every one** of the four logical structures (ruling out degenerately answering `"unknown"` everywhere); and
  2. **Self vs. Third-Person Transparency:** Whole-triple 95% bootstrap CI on $\Delta_{\text{C}}(\text{self} - \text{third\_person})$ contained within `[-0.10, +0.10]` (evaluated separately on `chalkboard_cot` [primary] and `zero_cot` [secondary], alongside item-level prediction agreement).
