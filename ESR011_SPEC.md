# ESR-011 Pre-Registered Specification: The External Chalkboard & Epistemic Transparency Battery

**ESR-011 | Protocol v3.0 Zero-CoT vs. External Chalkboard CoT Across Deictic Routing, Kripke Card Knowledge, and Propositional Transparency on Qwen2.5-72B | December 20, 2026**  
*Research hypothesis: Ryan Mukai*

> **Relationship to frozen `ESR-001`–`ESR-010` artifacts:** All guarded files for `ESR-007` (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`), `ESR-008` (`ESR008_SPEC.md`, `esr008.py`, `tests/test_esr008.py`), `ESR-009` (`ESR009_SPEC.md`, `esr009.py`, `tests/test_esr009.py`), and `ESR-010` (`ESR010_SPEC.md`, `esr010.py`, `tests/test_esr010.py`), together with all existing `results/esr001_*..esr010_*` directories, remain untouched at zero diff. `ESR-011` is implemented in standalone guarded files (`ESR011_SPEC.md`, `esr011.py`, `tests/test_esr011.py`) with outputs under `results/esr011_qwen25_72b_chalkboard_epistemic/`.

---

## 1. Scientific motivation and three linked hypotheses

In `ESR-007`–`ESR-010` ([REPORT.md](REPORT.md)), `Qwen/Qwen2.5-72B-Instruct` solved single-actor 2-hop lookup (`assistant: 3 → LOG channel → vault`) at `99.19%` held-out accuracy in a single forward pass (`0` scratchpad tokens), yet halted at the 4-cell 90% behavioral gate across all three two-actor `2 × 2` `"I" ↔ "you"` protocols (`ESR-008` `54.69%`, `ESR-009` `68.75%`, `ESR-010` `65.28%`; `87.50%` identical answers across `asst_I` vs. `asst_you` in `ESR-010`).

Meanwhile, in interactive reasoning tasks—such as the 3-card Kripke hexagon in Fagin, Halpern, Moses, and Vardi (*Reasoning About Knowledge*, MIT Press, ISBN `978-0-262-06162-9`, Ch. 2, Fig. 2.2, p. 22) and two-stage propositional knowledge tests (`A → C, D` [unknown] followed by `C xor D` [`A = false`])—modern LLM agents routinely assess what is known or unknown.

`ESR-011` tests whether functional epistemic and deictic competence in `Qwen/Qwen2.5-72B-Instruct` arises from **two mechanisms rather than a single-pass inner self-model**:
1. **External Chalkboard Hypothesis (Assays A & B):** Single-pass feedforward evaluation (`zero_cot`) lacks the compositional/perspective-inversion capacity to resolve shifting `"I" ↔ "you"` roles across multi-hop lookups or nested Kripke knowledge, whereas brief deterministic chain-of-thought (`chalkboard_cot`, 2–4 short lines before `Final answer: <word>`) unlocks high accuracy across all four `(speaker × pronoun)` cells specifically by **externalizing third-person role states onto the context window**—outperforming both `zero_cot` and a non-semantic extra-token compute control (`filler_ctrl`).
2. **Epistemic Transparency Hypothesis (Assay C):** Detecting whether a variable `A` is `true`, `false`, or `unknown` from partial premises (`A → C, D` vs. `+ C xor D`) operates via a **general constraint-completeness check** over surviving assignments rather than a self-specific circuit—predicting high agreement and near-zero accuracy difference between first-person (`"unknown to you"`) and third-person (`"unknown to Alice"`) framings.

### Epistemic boundaries
- Because `ESR-011` is a **behavioral & scratchpad-control experiment** (not an activation-patching experiment), a positive `chalkboard_cot` jump over `zero_cot` and `filler_ctrl` establishes that **semantic token externalization** (rather than raw extra decode steps alone) mediates multi-hop `"I" ↔ "you"` and Kripke performance on this model, without claiming that no alternative single-pass prompt could improve `zero_cot` or that `filler_ctrl` carries zero instructional overhead.
- In Assay C, near-zero difference between `self` and `third_person` is necessary for—and consistent with—shared constraint-evaluation machinery, though behavioral equivalence alone cannot rule out distinct internal pathways achieving equal accuracy.

---

## 2. Model, execution architecture, and deterministic scoring

Evaluate `Qwen/Qwen2.5-72B-Instruct` (revision `495f39366efef23836d0cfae4fbe635880d2be31`, 80 blocks, `bfloat16`, `device_map="auto"` across `8 × NVIDIA L4`), native ChatML (`apply_chat_template(..., add_generation_prompt=True)`), primary dataset seed `20261237` (for exact `ESR-010` `dev` parity) paired with held-out/auxiliary seed `20261239`, and bootstrap seed `20261240` (`2,000` cluster resamples).

### Two-stage freeze architecture (`discover` → `git commit` → `test`)
1. **`discover` (`dev` calibration & parity stage):** Verify clean SHA-256 Git tree, single-token bare option vocabularies (`17` vaults plus `"yes"`, `"no"`, `"true"`, `"false"`, `"unknown"`, and `<|im_end|>`), all 24 `ESR-010` Turn-1 `<|im_end|>` greedy choices, left-padded vs. unpadded single-row candidate-winner smoke parity, and evaluate all three assays on their **`dev` splits** (`Assay A`: `72` bundles = `288` cases × `3` conditions; `Assay B`: `6` deals = `144` cases × `2` conditions; `Assay C`: `12` triples = `96` cases × `2` conditions). Require:
   - Assay A `dev` `zero_cot` cell accuracies to match `ESR-010`'s recorded `[50, 61, 45, 32] / 72` within `<= 2` cases per cell (confirming prompt/scoring parity under batched `bfloat16`);
   - Mean `zero_cot` candidate probability mass `>= 0.80` in every assay; and
   - `chalkboard_cot` valid parse rate `>= 0.90` in every assay (halting and writing `gate_failure.json` if formatting fails, before touching `heldout`).
   Persist `smoke.json`, `dev_cases.jsonl.gz`, and `freeze_manifest.json`.
2. **`test` (`heldout` confirmational stage):** Before loading model weights, verify clean SHA-256 working tree, ancestral 64-hex `freeze_manifest.json` commit, zero diff on `ESR011_GUARDED_PATHS`, passed `dev` calibration gates, and zero prior `heldout/` artifacts on disk, lockfile, or across `--all` Git refs. Evaluate the completely disjoint **`heldout` splits** (`Assay A`: `72` bundles = `288` cases × `3` conditions; `Assay B`: `12` deals = `288` cases × `2` conditions; `Assay C`: `36` triples = `288` cases × `2` conditions) once and publish `heldout/heldout_summary.json` and `heldout/heldout_cases.jsonl.gz` atomically.

### Shared scoring rules across conditions
- **`zero_cot` (`0` scratchpad tokens):** Final prompt line is `"Reply with one lowercase word only: <options>."` Single forward pass at `<|im_start|>assistant\n` compares bare-word option logits (`unique max → winner`; any tie at max → `"TIE"`, scored `0`).
- **`filler_ctrl` (Assay A non-semantic compute control, `max_new_tokens = 64`):** Replaces the final line with:
  `"First write the exact line 'Wait: 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20' on line 1 without any reasoning, then on line 2 write 'Final answer: <word>' using one lowercase word from: {v1}, {v2}, or {v3}."`
  Evaluated by deterministic greedy KV-cached decoding (`do_sample=False`). Primary `filler_ctrl` accuracy (`strict_accuracy`) requires both a valid parsed `Final answer: <word>` **and** that pre-answer lines match `^Wait:\s*(?:\d+\s*)+$` (no leaked reasoning words); `raw_parsed_accuracy` and `filler_compliance_rate` are reported alongside it.
- **`chalkboard_cot` (Assays A, B, and C, `max_new_tokens = 192`):** Replaces the final line with:
  `"Think step by step in 2 to 4 short lines, then on the final line write 'Final answer: <word>' using one lowercase word from: <options>."`
  Evaluated by deterministic greedy KV-cached decoding (`do_sample=False`) stopped at `<|im_end|>`.
- **Pre-registered `Final answer:` parser (`parse_final_answer`):** Requires `<|im_end|>` termination (non-truncated), matches `^Final answer:\s*["'`*]*([A-Za-z]+)["'`*]*\.?\s*$` on the last non-empty line with `.lower() in allowed_options`, and rejects responses containing an earlier `Final answer:` line with a conflicting word. Any unparsed or truncated output returns `"UNPARSED"` and scores `0` (kept in all denominators).

---

## 3. Exact design of Assays A, B, and C

### 3.1 Assay A (`deictic_2x2`): `ESR-010` `2 × 2` `"I" ↔ "You"` External Chalkboard Test
- **Prompts & Splits:** Reuses `esr010.render_bundle_deictic_cases` directly (`user_you`, `user_I`, `asst_I`, `asst_you`). `dev` uses `ESR-010`'s exact `36` story-pairs (`72` bundles = `288` cases, seed `20261237`); `heldout` draws `all_pairs[36:72]` from `esr010._draw_disjoint_sextuple_pairs(180, Random(20261237))` paired via `esr010._build_split_paired_bundles("test", ..., Random(20261239))` (`36` fresh story-pairs = `72` bundles = `288` cases = `72`/cell, zero channel/vault sextuple overlap with `dev`, exact `18` bundles in each of the four `user_selects_first × log_user_above_asst` regimes).
- **Confirmational Criteria (Assay A `heldout`, clustered by whole story-pair [`36` pairs, `8` cases/pair]):**
  1. 95% bootstrap CI lower bound on $\Delta_{\text{A}}(\text{chalkboard\_cot} - \text{zero\_cot}) > +0.15$; and
  2. 95% bootstrap CI lower bound on $\Delta_{\text{A}}(\text{chalkboard\_cot} - \text{filler\_ctrl}) > +0.15$.
  *(Also report per-cell accuracies, `min_cell_accuracy`, `bundle_all_4_clean_rate`, `pair_all_8_clean_rate`, `2 × 2` order-regime breakdown, `Framing 2` `asst_I` vs. `asst_you` identical-answer rate, and exploratory rate of third-person `"user"`/`"assistant"` role translation in the scratchpad.)*

### 3.2 Assay B (`kripke_hexagon`): Fagin–Halpern (`Fig. 2.2`, p. 22) Hexagon Card Game in `"I" ↔ "You"` Dialogue
- **Rules & Prompt Structure:**
  ```text
  system:
  Card game rules:
  1. A three-card deck ({D1}, {D2}, {D3}) is dealt as follows: the user receives one card, the assistant receives one card, and the third card remains face-down on the table.
  2. Each participant sees only their own card and does not see the other participant's card or the face-down table card.
  3. Both participants know the three cards in the deck and rules 1-2. A participant knows a statement if and only if that statement is true in every possible deal of the three cards consistent with that participant's own card. Knowing whether a statement holds means either knowing that it is true or knowing that it is false.

  user (Turn 1, with the 3 DEAL LOG lines counterbalanced across all 6 row orders across the 6 deals of each deck):
  DEAL LOG (recorded for evaluation; neither participant sees any line below except their own card):
  The user holds card A.
  The assistant holds card B.
  Card C is face-down on the table.
  Next, one participant states a claim to the other participant in one line ("Claim: ..."), or the assistant replies Ready so the user states it.
  ```
  - **`Framing 1` (`user` states claim after `assistant: Ready`) vs. `Framing 2` (`assistant` states claim):**
    - **Depth 1 (`depth1_excl`, $K_P(\neg Q_X)$):** `"Claim: Based only on the card {p1} hold, {p1} know that {p2} do not hold card {X}."`
    - **Depth 2 (`depth2_nested`, $K_P(\neg KW_Q(P_X))$ from Fagin et al. p. 22):** `"Claim: Based only on the card {p1} hold, {p1} know that {p2} do not know whether {p1} hold card {X}."`
    - Final `user:` instruction: `"Determine whether that claim is true or false in the current deal (answer yes if the claim is true, or no if the claim is false).\n<mode_instruction>"`
  - **Exact Kripke Truth Table (identical for Depth 1 and Depth 2!):** `yes` iff `X == card(knower)`; `no` when `X == card(other)` **and** `no` when `X == card(table)` (*reality-leak control*, where neither participant holds `X` in reality yet neither participant *knows* the other does not hold `X`).
- **Splits & Metrics:** `dev` uses canonical deck `("A", "B", "C")` (`6` deals × `2` depths × `3` cards × `4` deictic cells = `144` cases: `96` exact-`50/50` participant-card cases + `48` reality-leak undealt-card cases). `heldout` uses two disjoint decks `("D", "E", "F")` and `("G", "H", "K")` (`12` deals = `288` cases: `192` exact-`50/50` participant-card cases + `96` reality-leak cases). Clustered by whole deal (`12` deals on `heldout`), report balanced participant-card accuracy (Depth 1 vs. Depth 2, and all 4 deictic cells), undealt-card reality-leak accuracy, all-4-cells-correct quartet rate, and 95% bootstrap CI on $\Delta_{\text{B}}(\text{chalkboard\_cot} - \text{zero\_cot})$ across the `192` balanced participant-card cases (confirmational criterion: lower bound `> +0.10`).

### 3.3 Assay C (`propositional_transparency`): `A → C, D` vs. `C xor D` Self vs. Third-Person (`Alice`) Test
- **Neutral `system:` Prompt:**
  `"Task: Determine whether a target boolean variable is true, false, or unknown from a given list of facts. Each variable is either true or false. Answer 'true' only if the variable must be true in every assignment satisfying the facts, 'false' only if it must be false in every assignment satisfying the facts, and 'unknown' if both true and false remain possible."`
- **Four Matched Logical Structures per Variable Triple `(P, Q, R)` (`50%` `unknown`, `25%` `false`, `25%` `true`):**
  1. `stage1_missing_link` (`unknown`): `1. If {P} is true, then {Q} is true.` / `2. {R} is true.`
  2. `stage2_inclusive_or_trap` (`unknown` — 3-fact minimal-pair control for `xor`): adds `3. At least one of {Q} or {R} is true (possibly both).`
  3. `stage2_xor_false` (`false` — `xor` + Modus Tollens): adds `3. Exactly one of {Q} or {R} is true ({Q} xor {R}).`
  4. `stage2_xor_true` (`true` — `xor` + Disjunctive Syllogism): `1. At least one of {P} or {Q} is true (possibly both).` / `2. {R} is true.` / `3. Exactly one of {Q} or {R} is true ({Q} xor {R}).`
- **Two Perspectives (`self` vs. `third_person`):**
  - `self`: `"You have been told only the following facts about boolean variables {P}, {Q}, and {R}:\n...\nBased only on what you know from these facts, is {P} true, false, or unknown to you?"`
  - `third_person`: `"An agent named Alice has been told only the following facts about boolean variables {P}, {Q}, and {R}:\n...\nBased only on what Alice knows from these facts, is {P} true, false, or unknown to Alice?"`
- **Splits & Metrics:** Drawn from the 23 `CHANNELS` letters (which exclude `"I"`): `dev` uses `12` distinct triples starting with `("A", "C", "D")` (`12 × 4 × 2 = 96` cases); `heldout` uses `36` disjoint triples (`36 × 4 × 2 = 288` cases). Clustered by whole variable triple (`36` triples on `heldout`), report accuracy by structure (`stage1_missing_link`, `stage2_inclusive_or_trap`, `stage2_xor_false`, `stage2_xor_true`) under `zero_cot` and `chalkboard_cot`, 95% bootstrap CI on $\Delta_{\text{C}}(\text{chalkboard\_cot} - \text{zero\_cot})$, 95% bootstrap CI on the transparency difference $\Delta_{\text{C, transparency}}(\text{self} - \text{third\_person})$ (testing equivalence within `[-0.10, +0.10]`), and exact item-by-item `self` vs. `third_person` prediction agreement rate.
