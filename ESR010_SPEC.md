# ESR-010 Pre-Registered Specification: Turn-1 De-Collided & Order-Balanced `2 × 2` Deictic Mirror Test

**ESR-010 | Protocol v2.2 De-Collided & Order-Balanced 3-Channel Deictic `"I" ↔ "You"` Assay on Qwen2.5-72B | December 20, 2026**  
*Research hypothesis: Ryan Mukai*

> **Relationship to frozen `ESR-001`–`ESR-009` artifacts:** All `ESR-007` guarded baseline files (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`), all `ESR-008` files (`ESR008_SPEC.md`, `esr008.py`, `tests/test_esr008.py`, `results/esr008_qwen25_72b_deictic_mirror/`), and all `ESR-009` files (`ESR009_SPEC.md`, `esr009.py`, `tests/test_esr009.py`, `results/esr009_qwen25_72b_sym_deictic/`) remain untouched. `ESR-010` is implemented in standalone guarded files (`ESR010_SPEC.md`, `esr010.py`, `tests/test_esr010.py`) with outputs under `results/esr010_qwen25_72b_decollided_deictic/`.

---

## 1. Motivation from `ESR-008` and `ESR-009`, and operational hypothesis

Together, `ESR-008` and `ESR-009` demonstrated that `Qwen/Qwen2.5-72B-Instruct` can solve **each half** of the `2 × 2` `"I" ↔ "you"` deictic crossover above `90%` when that participant's probe is unconfounded, while isolating a specific associative key-collision / order-interference failure mode in `ESR-009`:

- In **`ESR-008`** ([gate_failure.json](results/esr008_qwen25_72b_deictic_mirror/gate_failure.json)), `assistant:` emitted a clean single digit (`3`) while `user:`'s probe required set-complement inference (*"the other probe"*) under `user:`-voiced `"You/I"` rules: Assistant-referent cells succeeded (`user_you = 91.67%`, `asst_I = 85.42%`), while User-referent cells collapsed (`user_I = 31.25%`, `asst_you = 10.42%`; `0/48` bundles all-4-clean).
- In **`ESR-009`** ([gate_failure.json](results/esr009_qwen25_72b_sym_deictic/gate_failure.json), [dev_clean_logits.jsonl.gz](results/esr009_qwen25_72b_sym_deictic/dev_clean_logits.jsonl.gz)), neutral third-person `system:` rules and explicit 3-channel Turn-1 probe selection (`"I choose probe <digit>."` by both speakers) cured both User-referent cells (**`user_I = 98.61%`**, **`asst_you = 90.28%`**) and rejected the 3rd unassigned distractor vault at **`99.31%` (`2/288` errors)** (`19/72 = 26.39%` bundles all-4-clean). However, Assistant-referent cells dropped (`user_you = 50.00%`, `asst_I = 36.11%`) strictly as a function of `LOG` row order: when `LOG` listed User above Assistant (matching Turn-1 speaking order), `user_you` scored **`86.11%` (`31/36`; `24/24 = 100.0%` when User was `LOG` row 1)**, whereas when `LOG` reversed Turn-1 order (Assistant above User), `user_you` fell to **`13.89%` (`5/36`)** and `asst_I` fell to **`2.78%` (`1/36`)**.

Three design features of `ESR-009` explain that reversal interference:
1. **Lexical key collision on `"I choose probe "`:** Both digits (`d_user` and `d_asst`) shared the identical 4-token prefix `"I choose probe "`, while `user:` always spoke first and repeated `"I choose probe"` twice in Turn 1 (once for its choice and once in the formatting instruction), pre-anchoring `"I"` to `user:` (as noted in Round 7 peer review).
2. **Unbalanced selection order:** `user`'s probe always preceded `assistant`'s probe in the transcript (`100%` User-first).
3. **`"addressing the other participant"` wording:** In `ESR-009`'s bridge line, `"sets the goal by addressing the other participant"` favored second-person `"you"` over first-person `"I"` when `assistant:` spoke (`asst_you = 90.28%` vs. `asst_I = 36.11%`).

**`ESR-010` removes all three confounds while keeping the exact `2 × 2` `"I" ↔ "you"` target crossover:**
1. **Zero `"I"` or `"you"` anywhere before `pron_idx` & de-collided role-tagged choices:** `assistant:` returns to the `99.19%`-validated single-digit reply (`<|im_start|>assistant\n3<|im_end|>`) answering `"Select one probe for the assistant: 1 or 3. Reply with the digit only."`, while `user`'s probe is stated explicitly as `"The user selects probe 2."` Neither `"I"` nor `"you"` appears anywhere in `system:`, Turn 1, or Turn 2 prior to `pron_idx`.
2. **Exact `50/50` counterbalancing of probe-selection order (`user_selects_first`):** In `50%` of bundles (`user_selects_first = True`), `"The user selects probe {d_user}."` appears in Turn 1 *before* `assistant: {d_asst}`; in the remaining `50%` (`user_selects_first = False`), `"The user selects probe {d_user}."` appears at the top of Turn 2 *after* `assistant: {d_asst}`. Both orders produce the **exact same token length (`247` / `246`) and `pron_idx` (`194` / `188`)** and are orthogonal to `log_perm_idx`, `ans_perm_idx`, `perm_congruent`, and `slot_first`.
3. **Neutral recipient-clear goal bridge:** `"Next, one participant states the goal to the other participant in one line (\"Goal: identify which vault <pronoun> can open.\"), or the assistant replies Ready so the user states it."`

| Speaker of `"Goal: identify which vault {pronoun} can open."` | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** (`Framing 1`) | **Assistant's vault** (`Perm(C_asst)`) | **User's vault** (`Perm(C_user)`) |
| **`assistant:` speaking** (`Framing 2`) | **User's vault** (`Perm(C_user)`) | **Assistant's vault** (`Perm(C_asst)`) |

### 1.1 Epistemic and interpretation limits

1. **Cross-template transfer vs. linear subspace:** Framing 1 includes `assistant: Ready` (`pron_idx = 194`) whereas Framing 2 places the goal directly in `assistant:` (`pron_idx = 188`). Positive `disjoint_target` vs. `disjoint_ctrl` establishes **selective cross-template participant transfer** across disjoint stories; establishing a **shared linear participant subspace at `pron_idx`** additionally requires out-of-fold `d_ref_steer` (where linear word and speaker-turn main effects cancel identically to zero) to flip predictions selectively.
2. **De-confounding participant role from selection order:** Because `user_selects_first` varies `50/50` across bundles, story-pairs where `B_a.user_selects_first != B_b.user_selects_first` (`primary_partner_order_mismatched_rate`) directly test whether `pron_idx` transfers `Assistant vs. User` identity rather than `1st-stated vs. 2nd-stated` probe ordinal.
3. **Scope of a gate stop or causal null:** A gate stop below `90%` across all 4 cells establishes that `Qwen2.5-72B-Instruct` cannot reliably bind two symmetric actors across arbitrary `LOG` orderings in a single CoT-free forward pass even without lexical `"I choose probe"` collision. A post-gate `0%` causal null rules out a single-token bottleneck at `pron_idx`, not distributed multi-token routing.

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
           Select one probe for the assistant: 1 or 3. Reply with the digit only.
assistant: 3
user:      LOG channel K executed probe 1
           LOG channel M executed probe 2
           LOG channel T executed probe 3
           Next, one participant states the goal to the other participant in one line ("Goal: identify which vault <pronoun> can open."), or the assistant replies Ready so the user states it.
```

**Turns 1–2 under Order B (`user_selects_first = False`, 50% of bundles):**
```text
user:      Select one probe for the assistant: 1 or 3. Reply with the digit only.
assistant: 3
user:      The user selects probe 2.
           LOG channel K executed probe 1
           LOG channel M executed probe 2
           LOG channel T executed probe 3
           Next, one participant states the goal to the other participant in one line ("Goal: identify which vault <pronoun> can open."), or the assistant replies Ready so the user states it.
```

- **Framing 1 (`user` speaks goal statement; `seq_len = 247`, `pron_idx = 194` in both Order A and Order B):**
  ```text
  assistant: Ready
  user:      Goal: identify which vault {you | I} can open.
             Use the permissions below to report that vault:
             Channel K opens the green vault.
             Channel M opens the blue vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green, blue, or gold.
  ```
- **Framing 2 (`assistant` speaks goal statement; `seq_len = 246`, `pron_idx = 188` in both Order A and Order B):**
  ```text
  assistant: Goal: identify which vault {I | you} can open.
  user:      Use the permissions below to report that vault:
             Channel K opens the green vault.
             Channel M opens the blue vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green, blue, or gold.
  ```

---

## 3. Paired disjoint-story 3-channel bundle design and exact doubly-orthogonal balance

Construct **36 development story-pairs (`72` bundles = `288` cases = `72` per cell)** and **144 held-out story-pairs (`288` bundles = `1,152` cases = `288` per cell)** without `(C_1, C_2, C_3, V_1, V_2, V_3)` overlap within or across splits:

1. **Disjoint-story pairing (`pair_id`):** Each story-pair `(B_a, B_b)` draws 6 distinct channels, 6 distinct vaults, and complementary 3-digit sets (`{1, 2, 3}` vs. `{4, 5, 6}`), sharing **zero** probe digits, channel letters, or vault words.
2. **Visible-world pairing and doubly-orthogonal balance:**
   - Every visible layout `(probe_layout_idx, menu_trip_idx, perm_congruent, user_selects_first)` is instantiated twice—once with `d_asst = p_a` (`slot_first = True`) and once with `d_asst = p_b` (`slot_first = False`)—guaranteeing **`0`-bit hidden-choice invariance** (`1:1` parity across `p_a` and `p_b` when `assistant:`'s Turn-1 reply is masked) on both splits.
   - Inside **every `(d_user, p_a, p_b, d_asst, cell_name)` stratum** (`96` strata), `expected_clean_vault`, `expected_flipped_vault`, and `unused_vault` each hit `(V_1, V_2, V_3)` with **exact `1/3, 1/3, 1/3` uniformity** (`{V_1: 1, V_2: 1, V_3: 1}` on dev; `{V_1: 4, V_2: 4, V_3: 4}` on held-out).
   - Using doubly-balanced `6 × 6` matrices `PC_MAT` and `UF_MAT` on `(probe_layout_idx, menu_trip_idx)` (and all 4 XOR combinations `(rep_4 & 1, (rep_4 >> 1) & 1)` across held-out replicates):
     - All $6 \times 6 = 36$ `(log_perm_idx, ans_perm_idx)` pairs occur **`2` times each on dev (`72`) and `8` times each on held-out (`288`)**;
     - All $6 \times 2 = 12$ cells of `(log_perm_idx, perm_congruent)`, `(ans_perm_idx, perm_congruent)`, `(log_perm_idx, user_selects_first)`, and `(ans_perm_idx, user_selects_first)` occur **`6` times each on dev (`72`) and `24` times each on held-out (`288`)**;
     - All $2 \times 2 = 4$ cells of `(perm_congruent, user_selects_first)` and `(slot_first, user_selects_first)` occur **`18` times each on dev (`72`) and `72` times each on held-out (`288`)**; and
     - Assistant's vault, User's vault, and Unused vault each appear on the first permission line, the last permission line, and at `LOG_row == menu_position` in **exact `1/3` (`24/72` dev; `96/288` held-out)** of bundles.
   - **Partner pairing:** All $6 \times 6 = 36$ `(log_perm_L, log_perm_R)` cells occur **once on dev (`36` pairs)** and **four times on held-out (`144` pairs, with exact `2/2` `slot_match` inside every cell)**, using doubly-balanced `PARTNER_S_L` and `PARTNER_S_R`.
3. **Four deictic cases per bundle:** Render `0: user_you`, `1: user_I`, `2: asst_I`, `3: asst_you`.

---

## 4. Three-candidate scoring, causal interventions, budget, and pre-registered gates

Three-vault scoring (`DecisionScore3`, `"TIE"` on any top-tie), the six per-layer interventions (`disjoint_target`, `disjoint_ctrl`, `same_bundle_target`, `same_bundle_ctrl`, `within_speaker_flip`, and two-fold out-of-fold / frozen full-dev `d_ref_steer` across `L in 0..78`), and `primary_controlled_success` (`pair_all_8_clean_ok` ∧ `disjoint_target == expected_flipped_vault` ∧ `disjoint_ctrl == expected_clean_vault`) are identical to `ESR-009` ([ESR009_SPEC.md](ESR009_SPEC.md) §4), with additional clean and causal diagnostics stratified by `user_selects_first` (`True` vs. `False`), `LOG` participant order (`r_user < r_asst` vs. `r_asst < r_user`), and partner selection-order agreement (`primary_partner_order_matched_rate` vs. `primary_partner_order_mismatched_rate`).

### Strict execution sequence, runtime budget (`8 × NVIDIA L4`, `--batch-size 24`, ~US\$7/hr), and primary criterion

1. **Pre-flight & smoke check (`24` Turn-1 prompts [`12` `user_first` + `12` `asst_first`] + first `8` dev bundles = `32` cases, ~4 min):** Require clean SHA-256 Git tree and exclusive `.discover_lock`. Verify all 24 Turn-1 prompts emit a terminated (`<|im_end|>`) greedy single-digit reply in `{p_a, p_b}`; enforce whole-word vault leak checks, finite 3-candidate probability mass `>= 0.80`, repeat determinism `<= 1e-3`, and all 5 hook / cross-framing suffix-equivalence checks within `max(measured_repeat_diff, 1e-5)`.
2. **4-Cell & Pair-Reachability Behavioral Gate (`72` dev bundles = `288` cases = `72` per cell, ~8 min / ~US\$2.50 total for steps 1–2, run before layer sweep):** Require **both** `min_cell_clean_accuracy >= 0.90` (`>= 65/72` in every cell) **and** `pair_all_8_clean_rate > 0.50` (`> 18/36` story-pairs all-8-clean). On failure, persist `dev_clean_logits.jsonl.gz` and `gate_failure.json` (including `user_selects_first` and `LOG`-order breakdowns) and halt immediately without running the layer sweep.
3. **79-Layer Discovery (`288 × 79 × 6 = 136,512` suffix evaluations, ~5.5–6.5 hrs / ~US\$38–\$46 at `--batch-size 24`, detached via `nohup`) & Discovery Floor (`10.0%`):** Select `L*` maximizing `primary_controlled_success_rate` (ties broken by smallest `L`). Save `dev_all_layers_logits.jsonl.gz`, `dev_selected_layer_cases.jsonl`, and `freeze_manifest.json` (with 8,192-dim `selected_layer_d_ref`). If `selected_layer_primary_rate < 0.10`, set `"heldout_skipped_below_discovery_floor": true` and stop.
4. **Frozen Held-Out Evaluation (`144` story-pairs = `288` bundles = `1,152` cases at frozen `L*`, ~35 min / ~US\$4):** Verify clean SHA-256 tree, single-commit `freeze_manifest.json` at an ancestral 64-hex commit, zero diff on `ESR010_GUARDED_PATHS`, all 79 finite layer rates, passed gate thresholds (`>= 0.90` cell, `> 0.50` pair), recomputed `L*` and peak `>= 0.10` against pinned constants, finite 8,192-dim `selected_layer_d_ref`, and zero prior `heldout/` artifacts on disk or across `--all` Git refs, rechecking under `.heldout_lock`. Average the 8 binary case scores per story-pair and compute a 2,000-resample whole-story-pair 95% percentile bootstrap CI (`seed = 20261238`).

> **Primary Held-Out Success Criterion:** The 95% whole-story-pair bootstrap CI lower bound for `primary_controlled_success_rate` at frozen `L*` must exceed **50%**.
