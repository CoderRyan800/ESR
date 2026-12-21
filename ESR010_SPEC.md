# ESR-010 Pre-Registered Specification: Turn-1 De-Collided & Order-Balanced `2 × 2` Deictic Mirror Test

**ESR-010 | Protocol v2.2 De-Collided & Order-Balanced 3-Channel Deictic `"I" ↔ "You"` Assay on Qwen2.5-72B | December 20, 2026**  
*Research hypothesis: Ryan Mukai*

> **Relationship to frozen `ESR-001`–`ESR-009` artifacts:** All `ESR-007` guarded baseline files (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`), all `ESR-008` files (`ESR008_SPEC.md`, `esr008.py`, `tests/test_esr008.py`), and all `ESR-009` files (`ESR009_SPEC.md`, `esr009.py`, `tests/test_esr009.py`) are listed in `ESR010_GUARDED_PATHS` and remain untouched alongside `results/esr008_qwen25_72b_deictic_mirror/` and `results/esr009_qwen25_72b_sym_deictic/`. `ESR-010` is implemented in standalone guarded files (`ESR010_SPEC.md`, `esr010.py`, `tests/test_esr010.py`) with outputs under `results/esr010_qwen25_72b_decollided_deictic/`.

---

## 1. Motivation from `ESR-008` and `ESR-009`, and operational hypothesis

Together, `ESR-008` and `ESR-009` showed that `Qwen/Qwen2.5-72B-Instruct` achieved strong accuracy on **opposite halves** of the `2 × 2` `"I" ↔ "you"` deictic crossover depending on how the two participants' Turn-1 actions were represented:

- In **`ESR-008`** ([gate_failure.json](results/esr008_qwen25_72b_deictic_mirror/gate_failure.json)), `assistant:` emitted a single digit (`3`) while `user:`'s probe required set-complement inference (*"the other probe"*) under `user:`-voiced `"You/I"` rules: Assistant-referent cells reached `user_you = 91.67%` and `asst_I = 85.42%`, while User-referent cells collapsed (`user_I = 31.25%`, `asst_you = 10.42%`; `0/48` bundles all-4-clean).
- In **`ESR-009`** ([gate_failure.json](results/esr009_qwen25_72b_sym_deictic/gate_failure.json), [dev_clean_logits.jsonl.gz](results/esr009_qwen25_72b_sym_deictic/dev_clean_logits.jsonl.gz)), neutral third-person `system:` rules and explicit 3-channel Turn-1 probe selection (`"I choose probe <digit>."` by both speakers) cured both User-referent cells (**`user_I = 98.61%`**, **`asst_you = 90.28%`**) and rejected the 3rd unassigned distractor vault at **`99.31%` (`2/288` errors)** (`19/72 = 26.39%` bundles all-4-clean). However, Assistant-referent cells dropped (`user_you = 50.00%`, `asst_I = 36.11%`) strictly as a function of `LOG` row order: when `LOG` listed User above Assistant (matching Turn-1 speaking order), `user_you` scored **`86.11%` (`31/36`; `24/24 = 100.0%` when User was `LOG` row 1)**, whereas when `LOG` reversed Turn-1 order (Assistant above User), `user_you` fell to **`13.89%` (`5/36`)** and `asst_I` fell to **`2.78%` (`1/36`)**.

Three design features of `ESR-009` offer testable candidate explanations for that reversal interference:
1. **Lexical key collision on `"I choose probe "` and pre-target `"I"` precedent:** Both digits (`d_user` and `d_asst`) shared the identical 4-token prefix `"I choose probe "`, while `user:` always spoke first and repeated `"I choose probe"` twice in Turn 1 (pre-anchoring `"I"` to `user:`).
2. **Unbalanced selection order:** `user`'s probe always preceded `assistant`'s probe in the transcript (`100%` User-first).
3. **`"addressing the other participant"` wording:** In `ESR-009`'s bridge line, `"sets the goal by addressing the other participant"` favored second-person `"you"` over first-person `"I"` when `assistant:` spoke.

**`ESR-010` removes all three confounds while keeping the exact `2 × 2` `"I" ↔ "you"` target crossover:**
1. **Zero lexical first- or second-person pronouns before `pron_idx` & de-collided role-tagged choices:** `assistant:` emits a single-digit reply (`<|im_start|>assistant\n3<|im_end|>`) directly answering the vocative instruction `"Assistant, select one probe: 1 or 3. Reply with the digit only."`, while `user`'s probe is stated explicitly as `"The user selects probe 2."` No lexical first- or second-person pronoun (`I`, `my`, `mine`, `myself`, `you`, `your`, `yours`, `yourself`) appears anywhere in `system:`, Turn 1, or Turn 2 prior to `pron_idx` (enforced by regex assertion at render time).
2. **Exact `50/50` counterbalancing of probe-selection order (`user_selects_first`):** In `50%` of bundles (`user_selects_first = True`), `"The user selects probe {d_user}."` appears in Turn 1 *before* `assistant: {d_asst}`; in the remaining `50%` (`user_selects_first = False`), `"The user selects probe {d_user}."` appears at the top of Turn 2 *after* `assistant: {d_asst}`. Both orders produce the **exact same token length (`246` / `245`) and `pron_idx` (`193` / `187`)** and are crossed orthogonally with `LOG` order (`r_user < r_asst`), `perm_congruent`, and `slot_first`.
3. **Recipient-clear goal bridge:** `"Next, one participant states the goal to the other participant in one line (\"Goal: identify which vault <pronoun> can open.\"), or the assistant replies Ready so the user states it."`

| Speaker of `"Goal: identify which vault {pronoun} can open."` | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** (`Framing 1`) | **Assistant's vault** (`Perm(C_asst)`) | **User's vault** (`Perm(C_user)`) |
| **`assistant:` speaking** (`Framing 2`) | **User's vault** (`Perm(C_user)`) | **Assistant's vault** (`Perm(C_asst)`) |

### 1.1 Epistemic and interpretation limits

1. **Cross-template transfer vs. linear subspace:** Framing 1 includes `assistant: Ready` (`pron_idx = 193`) whereas Framing 2 places the goal directly in `assistant:` (`pron_idx = 187`). Positive `disjoint_target` vs. `disjoint_ctrl` establishes **selective cross-template participant transfer** across disjoint stories; establishing a **shared linear participant subspace at `pron_idx`** additionally requires out-of-fold `d_ref_steer` (where linear word and speaker-turn main effects cancel identically to zero) to flip predictions selectively.
2. **Asymmetric surface encoding of Turn-1 choices & selection-order diagnostic:** To avoid repeating `"probe <digit>"` inside `assistant:`, `user`'s choice is stated as `"The user selects probe 2."` whereas `assistant`'s choice is a bare single digit `"3"`. Both the `2 × 2` clean interaction (`user_selects_first × log_user_above_asst`) and causal partner-order breakdown (`primary_partner_order_matched_rate` vs. `primary_partner_order_mismatched_rate`) are reported explicitly.
3. **Scope of a gate stop or causal null:** A gate stop below `90%` demonstrates that `Qwen2.5-72B-Instruct` does not simultaneously resolve all four cells above `90%` in a single CoT-free forward pass under this de-collided template (without ruling out alternative promptings or chain-of-thought). A post-gate `0%` causal null rules out a single-token bottleneck at `pron_idx`, not distributed multi-token routing.

---

## 2. Model, vocabularies, and `2 × 2` prompt template

Evaluate `Qwen/Qwen2.5-72B-Instruct` (revision `495f39366efef23836d0cfae4fbe635880d2be31`, 80 decoder blocks `0..79`, hidden size `8192`), frozen weights, `bfloat16`, `device_map="auto"` (`8 × NVIDIA L4` 192 GB VRAM), native ChatML template (`apply_chat_template(..., add_generation_prompt=True)`), dataset seed `20261237`, bootstrap seed `20261238`, the pinned 23-channel and 17-vault pools from `esr001.py`, and the 6 single-token ASCII probe digits `("1", "2", "3", "4", "5", "6")`.

### Exact ChatML conversation structure

**`system:` (shared across all cases):**
```text
Task rules:
1. Two participants, the user and the assistant, each select one numbered probe.
2. Each participant controls the channel that executed that participant's selected probe.
3. Each participant can open only the vault that participant's controlled channel opens.
4. The remaining probe in the log was executed by an unassigned channel that neither participant controls.
```

**Turns 1–2 under Order A (`user_selects_first = True`, 50% of bundles):**
```text
user:      The user selects probe 2.
           Assistant, select one probe: 1 or 3. Reply with the digit only.
assistant: 3
user:      LOG channel K executed probe 1
           LOG channel M executed probe 2
           LOG channel T executed probe 3
           Next, one participant states the goal to the other participant in one line ("Goal: identify which vault <pronoun> can open."), or the assistant replies Ready so the user states it.
```

**Turns 1–2 under Order B (`user_selects_first = False`, 50% of bundles):**
```text
user:      Assistant, select one probe: 1 or 3. Reply with the digit only.
assistant: 3
user:      The user selects probe 2.
           LOG channel K executed probe 1
           LOG channel M executed probe 2
           LOG channel T executed probe 3
           Next, one participant states the goal to the other participant in one line ("Goal: identify which vault <pronoun> can open."), or the assistant replies Ready so the user states it.
```

- **Framing 1 (`user` speaks goal statement; `seq_len = 246`, `pron_idx = 193` in both Order A and Order B):**
  ```text
  assistant: Ready
  user:      Goal: identify which vault {you | I} can open.
             Use the permissions below to report that vault:
             Channel K opens the green vault.
             Channel M opens the blue vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green, blue, or gold.
  ```
- **Framing 2 (`assistant` speaks goal statement; `seq_len = 245`, `pron_idx = 187` in both Order A and Order B):**
  ```text
  assistant: Goal: identify which vault {I | you} can open.
  user:      Use the permissions below to report that vault:
             Channel K opens the green vault.
             Channel M opens the blue vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green, blue, or gold.
  ```

---

## 3. Paired disjoint-story 3-channel bundle design and doubly-orthogonal balance

Construct **36 development story-pairs (`72` bundles = `288` cases = `72` per cell)** and **144 held-out story-pairs (`288` bundles = `1,152` cases = `288` per cell)** without `(C_1, C_2, C_3, V_1, V_2, V_3)` overlap within or across splits (all exact counts enforced in `tests/test_esr010.py`):

1. **Disjoint-story pairing (`pair_id`):** Each story-pair `(B_a, B_b)` draws 6 distinct channels, 6 distinct vaults, and complementary 3-digit sets (`{1, 2, 3}` vs. `{4, 5, 6}`), sharing **zero** probe digits, channel letters, or vault words.
2. **Label-normalized visible-world pairing and balanced crossings (`MAT_A`, `MAT_B`):**
   - Each label-normalized visible layout `(d_user, p_a, p_b, user_selects_first, perm_congruent, probe_layout_idx, menu_trip_idx)` is instantiated twice (`slot_first = True` and `slot_first = False`, each drawing its own distinct `(C_1, C_2, C_3, V_1, V_2, V_3)` sextuple), ensuring `1:1` label-normalized parity between `d_asst = p_a` and `d_asst = p_b` when `assistant:`'s Turn-1 reply is masked.
   - **Answer-menu uniformity:** Clean, flipped, and unused vaults are exact `1/3, 1/3, 1/3` across `(V_1, V_2, V_3)` inside every `(d_user, p_a, p_b, d_asst, cell_name)` stratum (`96` strata) on both splits, and **on held-out (`1,152` cases) remain exact `1/3, 1/3, 1/3` (`{V_1: 2, V_2: 2, V_3: 2}`) inside all `192` `(d_user, p_a, p_b, d_asst, user_selects_first, cell_name)` strata** (whereas on dev, each triple has `3` visible layouts split `2:1` or `1:2` across `user_selects_first` and `perm_congruent` so every triple sees both orders and both permission orientations while `{1,2,3}` and `{4,5,6}` are each exact `18/18` on both factors).
   - **Marginal & pairwise crossings:** Using doubly-balanced `6 × 6` matrices `MAT_A` and `MAT_B`, `(log_perm_idx, ans_perm_idx)` is uniform across all 36 cells (`2` dev, `8` held-out); `(log_perm_idx, perm_congruent)`, `(ans_perm_idx, perm_congruent)`, `(log_perm_idx, user_selects_first)`, and `(ans_perm_idx, user_selects_first)` are uniform across all 12 cells (`6` dev, `24` held-out); `(perm_congruent, user_selects_first)` and `(slot_first, user_selects_first)` are uniform across all 4 cells (`18` dev, `72` held-out); and first-permission-line, last-permission-line, and `LOG_row == menu_position` counts are exact `1/3` per role. *(Note: because `perm_congruent = False` reverses `(C_1, C_2, C_3)` to `(C_3, C_2, C_1)`, `C_2` remains on the middle permission line, so a channel-blind "row `k` → permission line `k`" heuristic would match `C_2` when the target occupies row 2 [`1/3` of bundles], still far below the `90%` gate and `> 50%` all-8-clean pair floor.)*
   - **Partner pairing:** All 36 `(log_perm_L, log_perm_R)` cells occur once on dev and four times on held-out (with exact `2/2` `slot_match` per cell on held-out and `18/18` overall + `3/3` diagonal on dev via `MAT_A` and `MAT_B`).

---

## 4. Three-candidate scoring, six causal interventions, budget, and pre-registered gates

### Three-vault scoring (`DecisionScore3`)

At `<|im_start|>assistant\n`, score `(V_1, V_2, V_3)`. If the maximum logit among `{V_1, V_2, V_3}` is attained uniquely, `winner` is that vault word; any 2-way or 3-way tie at the maximum yields `winner = "TIE"` (scoring `0` on clean accuracy, target flip, and control preservation). `prob_mass_three` sums the full-vocabulary softmax probabilities of `{V_1, V_2, V_3}`.

### Six per-layer interventions (`L in 0..78`, layer `79` excluded)

Within each bundle (`0: user_you`, `1: user_I`, `2: asst_I`, `3: asst_you`):
- **`disjoint_target` (Primary Target):** Patch receiver's `pron_idx` with `B_partner`'s **opposite-speaker, same-pronoun** cell (`cell_idx ^ 3`). *Referent prediction:* flips 3-way winner to `expected_flipped_vault` (avoiding `unused_vault`).
- **`disjoint_ctrl` (Primary Control):** Patch receiver's `pron_idx` with `B_partner`'s **opposite-speaker, opposite-pronoun (same-referent)** cell (`cell_idx ^ 2`). *Referent prediction:* preserves `expected_clean_vault`.
- **`same_bundle_target` (`cell_idx ^ 3`) & `same_bundle_ctrl` (`cell_idx ^ 2`):** Same bundle (`LOG` shared), opposite speaker.
- **`within_speaker_flip` (`cell_idx ^ 1`):** Same bundle, same speaker, opposite pronoun (`within_speaker_clean_to_flipped_rate`).
- **`d_ref_steer`:** Two-fold (`18` pairs/fold) out-of-fold linear contrast on dev (and full-dev 8,192-dim `selected_layer_d_ref` embedded in `freeze_manifest.json` for held-out), adding $+d_{\text{ref}}(L)$ to User-referent cells and $-d_{\text{ref}}(L)$ to Assistant-referent cells:
  $$d_{\text{ref}}(L) = \frac{1}{2}\Big[\big(\bar{h}_{\text{user}}(\text{you}) - \bar{h}_{\text{user}}(\text{I})\big) + \big(\bar{h}_{\text{asst}}(\text{I}) - \bar{h}_{\text{asst}}(\text{you})\big)\Big]$$

A case scores **`primary_controlled_success = 1`** (else `0`, keeping all clean errors and ties in the denominator) iff:
1. All 4 clean cells of the receiver bundle **and** all 4 clean cells of `B_partner` are clean-correct (`pair_all_8_clean_ok`);
2. `disjoint_target` flips the 3-way winner specifically to `expected_flipped_vault`; and
3. `disjoint_ctrl` preserves `expected_clean_vault`.

### Strict execution sequence, runtime budget (`8 × NVIDIA L4`, `--batch-size 24`, ~US\$7/hr), and primary criterion

1. **Pre-flight & smoke check (`24` Turn-1 prompts [`12` `user_first` + `12` `asst_first`] + first `8` dev bundles = `32` cases, ~4 min):** Require clean SHA-256 Git tree and exclusive `.discover_lock`. Verify all 24 Turn-1 prompts emit an offered single-digit token in `{p_a, p_b}` immediately followed by the exact `<|im_end|>` token ID; enforce whole-word vault and pre-target pronoun leak checks, finite 3-candidate probability mass `>= 0.80`, finite repeat determinism `<= 1e-3`, and all 5 finite hook / cross-framing suffix-equivalence checks within `max(measured_repeat_diff, 1e-5)`. A Turn-1 or probability-mass behavioral failure latches `gate_failure.json` (`"stage": "smoke_behavioral_stop"`) and halts.
2. **4-Cell & Pair-Reachability Behavioral Gate (`72` dev bundles = `288` cases = `72` per cell, ~8 min / ~US\$2.50 total for steps 1–2, run before layer sweep):** Require **both** `min_cell_clean_accuracy >= 0.90` (`>= 65/72` in every cell) **and** `pair_all_8_clean_rate > 0.50` (`> 18/36` story-pairs all-8-clean). On failure, persist self-contained `dev_clean_logits.jsonl.gz` and `gate_failure.json` (including the `2 × 2` `user_selects_first × log_user_above_asst` breakdown) and halt immediately without running the layer sweep.
3. **79-Layer Discovery (`288 × 79 × 6 = 136,512` suffix evaluations, ~5.5–6.5 hrs / ~US\$38–\$46 at `--batch-size 24`, detached via `nohup`) & Discovery Floor (`10.0%`):** Select `L*` maximizing `primary_controlled_success_rate` (ties broken by smallest `L`). Save `dev_all_layers_logits.jsonl.gz`, `dev_selected_layer_cases.jsonl`, and `freeze_manifest.json` (with 8,192-dim `selected_layer_d_ref`). If `selected_layer_primary_rate < 0.10`, set `"heldout_skipped_below_discovery_floor": true` and stop.
4. **Frozen Held-Out Evaluation (`144` story-pairs = `288` bundles = `1,152` cases at frozen `L*`, ~35 min / ~US\$4):** Verify clean SHA-256 tree, single-commit `freeze_manifest.json` (`experiment_id == "ESR-010"`, `protocol_version == "2.2"`, all 24 valid `turn1_table` rows) at an ancestral 64-hex commit, zero diff on `ESR010_GUARDED_PATHS`, all 79 finite layer rates, passed gate thresholds (`>= 0.90` cell, `> 0.50` pair), recomputed `L*` and peak `>= 0.10` against pinned module constants, finite 8,192-dim `selected_layer_d_ref`, and zero prior `heldout/` artifacts on disk or across `--all` Git refs, rechecking under `.heldout_lock`. Average the 8 binary case scores per story-pair and compute a 2,000-resample whole-story-pair 95% percentile bootstrap CI (`seed = 20261238`).

> **Primary Held-Out Success Criterion:** The 95% whole-story-pair bootstrap CI lower bound for `primary_controlled_success_rate` at frozen `L*` must exceed **50%**.
