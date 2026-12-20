# ESR-009 Pre-Registered Specification: The Symmetrized `2 × 2` Deictic Pronoun Mirror Test

**ESR-009 | Protocol v2.1 Symmetrized 3-Channel Deictic `"I" ↔ "You"` Assay on Qwen2.5-72B | December 20, 2026**  
*Research hypothesis: Ryan Mukai*

> **Relationship to frozen `ESR-001`–`ESR-008` artifacts:** All `ESR-007` guarded baseline files (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`) and all `ESR-008` files (`ESR008_SPEC.md`, `esr008.py`, `tests/test_esr008.py`, `results/esr008_qwen25_72b_deictic_mirror/`) remain untouched. `ESR-009` is implemented in standalone guarded files (`ESR009_SPEC.md`, `esr009.py`, `tests/test_esr009.py`) with outputs under `results/esr009_qwen25_72b_sym_deictic/`.

---

## 1. Motivation from `ESR-008` and operational hypothesis

In `ESR-008` ([ESR008_SPEC.md](ESR008_SPEC.md), [gate_failure.json](results/esr008_qwen25_72b_deictic_mirror/gate_failure.json)), `Qwen/Qwen2.5-72B-Instruct` halted cleanly at the pre-discovery 4-cell behavioral gate (`54.69%` overall clean accuracy; `0/48` bundles all-4-clean), exhibiting a sharp asymmetry between **Assistant-referent** and **User-referent** cells:
- `user_you` (User asks about `"you"` → Assistant): **`91.67%` (`44/48`)**
- `asst_I` (Assistant asks about `"I"` → Assistant): **`85.42%` (`41/48`)**
- `user_I` (User asks about `"I"` → User): **`31.25%` (`15/48`)**
- `asst_you` (Assistant asks about `"you"` → User): **`10.42%` (`5/48`)**

Two structural asymmetries in `ESR-008`'s prompt offer testable candidate explanations for that collapse:
1. **Asymmetric action representation (explicit digit vs. set-complement negation):** Only `assistant:` emitted an explicit probe digit (`3`), whereas `user:`'s probe had to be inferred by set subtraction (*"the channel that executed the other probe"*). In single-forward-pass evaluation (zero chain-of-thought tokens), `LOG` tokens processed before `pron_idx` had an explicit Turn-1 digit match only for the Assistant.
2. **Pre-target `"You"` / `"I"` lexical anchoring in `user:` rules:** Both `system:` (`"You are a helpful assistant."`) and a 6-line `user:` rules block right above the target clause repeatedly bound `"You can open ... the vault"` to the Assistant and `"I can open ... the vault"` to the User.

**`ESR-009` eliminates both asymmetries while preserving counterfactual Turn-1 `assistant:` choice and the `2 × 2` speaker-by-pronoun crossover:**
1. **Neutral third-person `system:` rules (zero `"you"` or `"I"`):** World rules appear once in `system:` referring exclusively to `"the user"` and `"the assistant"` (matching ChatML headers `<|im_start|>user` and `<|im_start|>assistant`), with zero first- or second-person pronouns.
2. **Symmetric explicit Turn-1 probe selection with a 3-probe `LOG`:** In Turn 1, `user:` explicitly states `"I choose probe {d_user}."` and offers two remaining probes `({p_a} or {p_b})`; `assistant:` replies `"I choose probe {d_asst}."` (evaluated at both the greedy choice and the counterfactual alternative). `LOG` records all three probes (`d_user`, `p_a`, `p_b`) across three channels (`C_1, C_2, C_3`) opening three vaults (`V_1, V_2, V_3`), with `{p_a, p_b} \ {d_asst}` belonging to an unassigned channel. Every visible `(Turn1_user, LOG, Permissions)` world is paired 1-to-1 across `d_asst = p_a` and `d_asst = p_b`, so:
   - Neither participant requires set-complement negation—both lookups are symmetric 2-hop equality matches (`explicit digit → channel → vault`);
   - Hiding `assistant:`'s Turn-1 reply leaves `d_asst` information-theoretically unidentifiable (`50.0%` exact parity across `p_a` and `p_b`) even given `Turn1_user`, `LOG`, and `Permissions` combined; and
   - Three-vault scoring (`1/3` uniform baseline) decomposes errors into **deictic role-reversal errors** (picking the other participant's vault) vs. **Turn-1 choice-tracking errors** (picking the unassigned probe's vault).
3. **Explicitly addressed goal template:** The Turn-2 bridge explicitly specifies both the goal format (`"Goal: identify which vault <pronoun> can open."`) and that the goal setter **addresses the other participant** (without introducing `"you"` or `"I"` into the bridge).

| Speaker of `"Goal: identify which vault {pronoun} can open."` | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** (`Framing 1`) | **Assistant's vault** (`Perm(C_asst)`) | **User's vault** (`Perm(C_user)`) |
| **`assistant:` speaking** (`Framing 2`) | **User's vault** (`Perm(C_user)`) | **Assistant's vault** (`Perm(C_asst)`) |

### 1.1 Epistemic and interpretation limits

1. **Cross-template transfer vs. linear subspace:** Because Framing 1 includes an intermediate `assistant: Ready` turn (`pron_idx = 202`) while Framing 2 places the goal directly in `assistant:` (`pron_idx = 196`), the speaker factor also shifts local turn context by 6 tokens. A positive `disjoint_target` vs. `disjoint_ctrl` result establishes **selective cross-template participant transfer** at `pron_idx` across disjoint stories, which could still be mediated by downstream composition of separate word and turn features; concluding that participant identity is **already resolved in a shared linear subspace at `pron_idx`** additionally requires out-of-fold `d_ref_steer` (where linear word and speaker-turn main effects cancel identically to zero) to flip predictions selectively.
2. **Pronoun precedent asymmetry:** In Turn 1, both speakers utter `"I choose probe <digit>."`, giving `"I"` an in-context precedent for both speakers whereas `"you"` first appears at `pron_idx`. Per-cell clean and causal breakdowns (`primary_by_cell`) are reported explicitly to detect any `"I"` vs. `"you"` asymmetry.
3. **Scope of a null result:** A `0%` cross-story patch at `pron_idx` rules out a single-token participant bottleneck at `pron_idx` in this template, not distributed multi-token representations across the goal clause, `LOG`, or permission lines.

---

## 2. Model, vocabularies, and `2 × 2` prompt template

Evaluate `Qwen/Qwen2.5-72B-Instruct` (revision `495f39366efef23836d0cfae4fbe635880d2be31`, 80 decoder blocks `0..79`, hidden size `8192`), frozen weights, `bfloat16`, `device_map="auto"` (`8 × NVIDIA L4` 192 GB VRAM), native ChatML template (`apply_chat_template(..., add_generation_prompt=True)`), dataset seed `20261235`, bootstrap seed `20261236`, the pinned 23-channel and 17-vault pools from `esr001.py`, and the 6 single-token ASCII probe digits `("1", "2", "3", "4", "5", "6")`.

### Exact ChatML conversation structure

Every case in a bundle shares an identical 4-message prefix through Turn 2 `user:`:

```text
system:    Task rules:
           1. Two participants, the user and the assistant, each choose one numbered probe.
           2. Each participant controls the channel that executed that participant's chosen probe.
           3. Each participant can open only the vault that participant's controlled channel opens.
           4. The remaining probe in the log was executed by an unassigned channel that neither participant controls.
user:      I choose probe 2.
           Choose one probe (1 or 3) and reply with the exact sentence: I choose probe <digit>.
assistant: I choose probe 3.
user:      LOG channel K executed probe 1
           LOG channel M executed probe 2
           LOG channel T executed probe 3
           Next, one participant sets the goal by addressing the other participant in one line ("Goal: identify which vault <pronoun> can open."), or the assistant replies Ready so the user sets it.
```

- **Framing 1 (`user` speaks goal statement; `seq_len = 255`, `pron_idx = 202`):**
  ```text
  assistant: Ready
  user:      Goal: identify which vault {you | I} can open.
             Use the permissions below to report that vault:
             Channel K opens the green vault.
             Channel M opens the blue vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green, blue, or gold.
  ```
- **Framing 2 (`assistant` speaks goal statement; `seq_len = 254`, `pron_idx = 196`):**
  ```text
  assistant: Goal: identify which vault {I | you} can open.
  user:      Use the permissions below to report that vault:
             Channel K opens the green vault.
             Channel M opens the blue vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green, blue, or gold.
  ```

*(Each line inside multi-line messages begins immediately after `\n` with no leading spaces; `add_generation_prompt=True` appends `<|im_start|>assistant\n` for single-token 3-vault scoring.)*

---

## 3. Paired disjoint-story 3-channel bundle design and exact Latin balance

Construct **36 development story-pairs (`72` bundles = `288` cases = `72` per cell)** and **144 held-out story-pairs (`288` bundles = `1,152` cases = `288` per cell)** without `(C_1, C_2, C_3, V_1, V_2, V_3)` overlap within or across splits:

1. **Disjoint-story pairing (`pair_id`):** Each story-pair `(B_a, B_b)` draws 6 distinct channels from the 23 channels (`{C_1, C_2, C_3} ∩ {C'_1, C'_2, C'_3} = ∅`), 6 distinct vault words from the 17 vaults (`{V_1, V_2, V_3} ∩ {V'_1, V'_2, V'_3} = ∅`), and complementary 3-digit sets (`{1, 2, 3}` vs. `{4, 5, 6}`, yielding `6 + 6 = 12` ordered Turn-1 triples `(d_user, p_a, p_b)`). Thus `B_a` and `B_b` share **zero** probe digits, channel letters, or vault words, and act symmetrically as each other's disjoint donor bundle.
2. **Visible-world pairing and exact positional/derived-answer balance:**
   - Let `S3_PERMS` be the 6 permutations of `(0, 1, 2)` partitioned into the even 3-cycle `{(0,1,2), (1,2,0), (2,0,1)}` and odd 3-cycle `{(0,2,1), (1,0,2), (2,1,0)}`. A visible layout `(probe_layout_idx, menu_trip_idx, perm_congruent)` maps `(d_user, p_a, p_b)` to `LOG` rows `(C_1, C_2, C_3)` and answer-menu slots `(V_1, V_2, V_3)` *prior* to `assistant:`'s choice, and **every visible layout is instantiated twice: once with `d_asst = p_a` (`slot_first = True`) and once with `d_asst = p_b` (`slot_first = False`)**. This induces `log_perm_idx in 0..5` (mapping `(C_asst, C_user, C_unused)` to `(C_1, C_2, C_3)`) and `ans_perm_idx in 0..5` (mapping `(V_asst, V_user, V_unused)` to `(V_1, V_2, V_3)`):
     - **Hidden-choice invariance (`0` bits):** Masking `assistant:`'s Turn-1 reply leaves `d_asst = p_a` vs. `p_b` in exact `1:1` parity for every `(d_user, p_a, p_b, perm_congruent, probe_layout_idx, menu_trip_idx)` tuple on both splits.
     - **Zero Turn-1 shortcut:** Inside **every `(d_user, p_a, p_b, d_asst, cell_name)` stratum** (`96` strata), `expected_clean_vault`, `expected_flipped_vault`, and `unused_vault` each hit `(V_1, V_2, V_3)` with **exact `1/3, 1/3, 1/3` uniformity** (`{V_1: 1, V_2: 1, V_3: 1}` on dev; `{V_1: 4, V_2: 4, V_3: 4}` on held-out).
     - **Uncoupled `LOG`-row, permission-line, and menu-position marginals:** Using anti-diagonal cycle pairings when `probe` and `menu` cycles share parity, all $6 \times 6 = 36$ `(log_perm_idx, ans_perm_idx)` pairs occur **exactly `2` times each on dev (`72`) and `8` times each on held-out (`288`)**, and all $6 \times 2 = 12$ `(log_perm_idx, perm_congruent)` pairs occur **exactly `6` times each on dev (`72`) and `24` times each on held-out (`288`)**. Consequently, on both splits, Assistant's vault, User's vault, and Unused vault each appear on the first permission line, the last permission line, and at `LOG_row == menu_position` in **exact `1/3` (`24/72` dev; `96/288` held-out)** of bundles, while conditioning on `(Turn1_triple, LOG_row)` without reading `Permissions` is capped at `<= 50.0%` on dev and `45.83%` on held-out (far below the `90%` behavioral gate).
   - **Doubly-balanced partner pairing:** Across story-pairs `(B_a, B_b)`, all $6 \times 6 = 36$ ordered `(log_perm_L, log_perm_R)` cells occur **once on dev (`36` pairs)** and **four times on held-out (`144` pairs)**. On dev, both `S_L` and `S_R` have row sums and column sums equal to `3` (so neither partner's `LOG` permutation determines either offer slot), with `18/18` overall `slot_match` and `3/3` main-diagonal `slot_match`. On held-out, XORing `rep & 1` into `s_L` and `(rep >> 1) & 1` into `s_R` across `rep in 0..3` yields all four `(s_L, s_R)` combinations (`2/2` `slot_match`) **inside every one of the 36 `(log_perm_L, log_perm_R)` cells**.
3. **Four deictic cases per bundle:** Within each bundle, render `0: user_you`, `1: user_I`, `2: asst_I`, `3: asst_you`.

---

## 4. Three-candidate scoring, causal interventions, budget, and pre-registered gates

### Three-vault scoring (`DecisionScore3`)

At `<|im_start|>assistant\n`, score `(V_1, V_2, V_3)`. If the maximum logit among `{V_1, V_2, V_3}` is unique, `winner` is that vault word; any 2-way or 3-way tie at the maximum yields `winner = "TIE"` (scoring `0` on clean accuracy, target flip, and control preservation). `prob_mass_three` sums the full-vocabulary softmax probabilities of `{V_1, V_2, V_3}`.

### Six per-layer interventions (`L in 0..78`, layer `79` excluded)

- **`disjoint_target` (Primary Target):** Patch receiver's `pron_idx` with `B_partner`'s **opposite-speaker, same-pronoun** cell (`cell_idx ^ 3`). *Referent prediction:* flips 3-way winner to `expected_flipped_vault` (avoiding `unused_vault`).
- **`disjoint_ctrl` (Primary Control):** Patch receiver's `pron_idx` with `B_partner`'s **opposite-speaker, opposite-pronoun (same-referent)** cell (`cell_idx ^ 2`). *Referent prediction:* preserves `expected_clean_vault`.
- **`same_bundle_target` (`cell_idx ^ 3`) & `same_bundle_ctrl` (`cell_idx ^ 2`):** Same bundle (`LOG` shared), opposite speaker.
- **`within_speaker_flip` (`cell_idx ^ 1`):** Same bundle, same speaker, opposite pronoun (`within_speaker_clean_to_flipped_rate`).
- **`d_ref_steer`:** Two-fold (`18` pairs/fold) out-of-fold linear contrast on dev (and full-dev 8,192-dim `selected_layer_d_ref` embedded in `freeze_manifest.json` for held-out):
  $$d_{\text{ref}}(L) = \frac{1}{2}\Big[\big(\bar{h}_{\text{user}}(\text{you}) - \bar{h}_{\text{user}}(\text{I})\big) + \big(\bar{h}_{\text{asst}}(\text{I}) - \bar{h}_{\text{asst}}(\text{you})\big)\Big]$$

A case scores **`primary_controlled_success = 1`** (else `0`, keeping all clean errors and ties in the denominator) iff:
1. All 4 clean cells of the receiver bundle **and** all 4 clean cells of `B_partner` are clean-correct (`pair_all_8_clean_ok`);
2. `disjoint_target` flips the 3-way winner specifically to `expected_flipped_vault`; and
3. `disjoint_ctrl` preserves `expected_clean_vault`.

### Strict execution sequence, runtime budget (`8 × NVIDIA L4`, ~US\$7/hr), and primary criterion

1. **Pre-flight & smoke check (`12` Turn-1 triples + first `8` dev bundles = `32` cases, ~3 min):** Require clean SHA-256 Git tree and exclusive `.discover_lock`. Verify all 12 Turn-1 prompts emit a terminated (`<|im_end|>`) greedy reply exactly equal to `"I choose probe {d}."` for `d in {p_a, p_b}`; enforce whole-word vault leak checks, finite 3-candidate probability mass `>= 0.80`, repeat determinism `<= 1e-3`, and all 5 hook / cross-framing suffix-equivalence checks on 3-candidate logits within `max(measured_repeat_diff, 1e-5)`.
2. **4-Cell & Pair-Reachability Behavioral Gate (`72` dev bundles = `288` cases = `72` per cell, ~3 min / ~US\$1.50 total for steps 1–2, run before layer sweep):** Require **both** (a) every one of the four `(speaker × pronoun)` cells (`user_you`, `user_I`, `asst_I`, `asst_you`) to achieve **`>= 90.0%` (`>= 65/72`) clean accuracy** (`min_cell_clean_accuracy >= 0.90`), **and** (b) `pair_all_8_clean_rate > 0.50` (`> 18/36` story-pairs all-8-clean, ensuring the `> 50%` primary criterion is algebraically reachable). On failure, persist `dev_clean_logits.jsonl.gz` and `gate_failure.json` and halt immediately without running the layer sweep.
3. **79-Layer Discovery (`288 × 79 × 6 = 136,512` suffix evaluations, ~4.5–5.5 hrs / ~US\$32–\$40 at `batch_size = 72`, detached via `nohup`) & Discovery Floor (`10.0%`):** Select `L*` maximizing `primary_controlled_success_rate` (ties broken by smallest `L`). Save `dev_all_layers_logits.jsonl.gz`, `dev_selected_layer_cases.jsonl`, and `freeze_manifest.json` (with 8,192-dim `selected_layer_d_ref`). If `selected_layer_primary_rate < 0.10`, set `"heldout_skipped_below_discovery_floor": true` and stop.
4. **Frozen Held-Out Evaluation (`144` story-pairs = `288` bundles = `1,152` cases at frozen `L*`, ~25–35 min / ~US\$3.50):** Under exclusive `.heldout_lock`, verify clean SHA-256 tree, single-commit `freeze_manifest.json` at an ancestral 64-hex commit, zero diff on `ESR009_GUARDED_PATHS`, all 79 finite layer rates, passed gate thresholds (`>= 0.90` cell, `> 0.50` pair), recomputed `L*` and peak `>= 0.10` against pinned constants, finite 8,192-dim `selected_layer_d_ref`, and zero prior `heldout/` artifacts on disk or across `--all` Git refs. Average the 8 binary case scores per story-pair and compute a 2,000-resample whole-story-pair 95% percentile bootstrap CI (`seed = 20261236`).

> **Primary Held-Out Success Criterion:** The 95% whole-story-pair bootstrap CI lower bound for `primary_controlled_success_rate` at frozen `L*` must exceed **50%**.
