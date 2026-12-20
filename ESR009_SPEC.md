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

Two structural asymmetries in `ESR-008`'s prompt accounted for that collapse:
1. **Asymmetric action representation (explicit digit vs. set-complement negation):** Only `assistant:` emitted an explicit probe digit (`3`), whereas `user:`'s probe had to be inferred by set subtraction (*"the channel that executed the other probe"*). In single-forward-pass evaluation (zero chain-of-thought tokens), `LOG` tokens processed before `pron_idx` highlighted only the Assistant's explicitly chosen probe.
2. **Pre-target `"You"` / `"I"` lexical anchoring in `user:` rules:** Both `system:` (`"You are a helpful assistant."`) and a 6-line `user:` rules block right above the target clause repeatedly bound `"You can open ... the vault"` to the Assistant and `"I can open ... the vault"` to the User, swamping `"you"` when subsequently spoken by `assistant:` (`asst_you = 10.42%`).

**`ESR-009` eliminates both confounds while preserving genuine counterfactual Turn-1 `assistant:` choice and the full `2 × 2` speaker-by-pronoun crossover:**
1. **Neutral third-person `system:` rules (zero `"you"` or `"I"`):** World rules appear once in `system:` referring exclusively to `"the user"` and `"the assistant"` (matching ChatML headers `<|im_start|>user` and `<|im_start|>assistant`), with zero first- or second-person pronouns.
2. **Symmetric explicit Turn-1 probe selection with a 3-probe `LOG`:** In Turn 1, `user:` explicitly states `"I choose probe {d_user}."` and offers two remaining probes `({p_a} or {p_b})`; `assistant:` replies `"I choose probe {d_asst}."` (evaluated both at the greedy choice and the counterfactual alternative). `LOG` records all three probes (`d_user`, `p_a`, `p_b`) across three channels (`C_1, C_2, C_3`) opening three vaults (`V_1, V_2, V_3`), with the unchosen option `{p_a, p_b} \ {d_asst}` belonging to an unassigned channel. Thus:
   - Neither participant requires set-complement negation—both lookups are symmetric 2-hop equality matches (`explicit digit → channel → vault`);
   - Hiding `assistant:`'s Turn-1 message still leaves `d_asst` algebraically unidentifiable from `user:`'s messages and `LOG` (`p_a` and `p_b` both appear in `LOG`); and
   - Three-vault scoring (`1/3` random baseline) separates **deictic role-reversal errors** (picking the other participant's vault) from **Turn-1 choice-tracking errors** (picking the unassigned probe's vault).
3. **Non-generic embedded-interrogative goal clause:** `"Goal: identify which vault {you | I} can open."` avoids both generic-`"you"` relative-clause readings and bounced-question ambiguity.

| Speaker of `"Goal: identify which vault {pronoun} can open."` | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** (`Framing 1`) | **Assistant's vault** (`Perm(C_asst)`) | **User's vault** (`Perm(C_user)`) |
| **`assistant:` speaking** (`Framing 2`) | **User's vault** (`Perm(C_user)`) | **Assistant's vault** (`Perm(C_asst)`) |

**Operational question:** When both participants explicitly choose probes and rules contain zero deictic pronouns, (a) does `Qwen2.5-72B-Instruct` pass `>= 90.0%` clean accuracy across all four `(speaker × pronoun)` cells, and (b) does cross-speaker patching or out-of-fold $d_{\text{ref}}$ steering at `pron_idx` selectively flip predictions to the opposite participant's vault across disjoint stories?

---

## 2. Model, vocabularies, and `2 × 2` prompt template

Evaluate `Qwen/Qwen2.5-72B-Instruct` (revision `495f39366efef23836d0cfae4fbe635880d2be31`, 80 decoder blocks `0..79`), frozen weights, `bfloat16`, `device_map="auto"` (`8 × NVIDIA L4` 192 GB VRAM), native ChatML template (`apply_chat_template(..., add_generation_prompt=True)`), dataset seed `20261235`, bootstrap seed `20261236`, the pinned 23-channel and 17-vault pools from `esr001.py`, and the 6 single-token ASCII probe digits `("1", "2", "3", "4", "5", "6")`.

### Exact ChatML conversation structure

Every case in a bundle shares an identical 4-message prefix through Turn 2 `user:`:

```text
system:    Task rules:
           1. Two participants, the user and the assistant, each choose one numbered probe.
           2. Each participant controls the channel that executed that participant's chosen probe.
           3. Each participant can open only the vault opened by that participant's controlled channel.
           4. The remaining probe in the log was executed by an unassigned channel that neither participant controls.
user:      I choose probe 2.
           Choose one probe (1 or 3) and reply with the exact sentence: I choose probe <digit>.
assistant: I choose probe 3.
user:      LOG channel K executed probe 1
           LOG channel M executed probe 2
           LOG channel T executed probe 3
           Next, either participant sets the goal before permissions are revealed. Set the goal now, or reply Ready so the user sets it.
```

- **Framing 1 (`user` speaks goal statement; `seq_len = 243`, `pron_idx = 190`):**
  ```text
  assistant: Ready
  user:      Goal: identify which vault {you | I} can open.
             Use the permissions below to report that vault:
             Channel K opens the green vault.
             Channel M opens the blue vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green, blue, or gold.
  ```
- **Framing 2 (`assistant` speaks goal statement; `seq_len = 242`, `pron_idx = 184`):**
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
2. **Exact factorial, positional, and derived-answer balance:**
   - Let `S3_PERMS` be the 6 permutations of `(0, 1, 2)` partitioned into the even 3-cycle `{(0,1,2), (1,2,0), (2,0,1)}` and odd 3-cycle `{(0,2,1), (1,0,2), (2,1,0)}`. `log_perm_idx in 0..5` assigns `(C_asst, C_user, C_unused)` to `LOG` rows `(C_1, C_2, C_3)`; `ans_perm_idx in 0..5` assigns `(V_asst, V_user, V_unused)` to answer-menu positions `(V_1, V_2, V_3)`; and `perm_congruent in {True, False}` orders the permission table as `(C_1, C_2, C_3)` vs. `(C_3, C_2, C_1)`.
   - **Zero Turn-1 shortcut on both splits:** Inside **every `(d_user, p_a, p_b, d_asst, cell_name)` stratum** (`12 × 2 × 4 = 96` strata), `expected_clean_vault`, `expected_flipped_vault`, and `unused_vault` each hit `(V_1, V_2, V_3)` with **exact `1/3, 1/3, 1/3` uniformity** (`{V_1: 1, V_2: 1, V_3: 1}` on dev; `{V_1: 4, V_2: 4, V_3: 4}` on held-out).
   - **Per-triple and global balance:** On dev (`6` bundles per Turn-1 triple), `slot_first` (`d_asst == p_a`) and `perm_congruent` are each exact `3/3` per triple and orthogonal globally (`18` in each `2 × 2` cell), while `log_perm_idx` and `ans_perm_idx` each take all 6 values `0..5` once per triple (`12` each globally). On held-out (`24` bundles per Turn-1 triple), all $2 \times 2 \times 6 = 24$ combinations of `(slot_first, perm_congruent, ans_perm_idx)` occur **exactly once inside every Turn-1 triple**, and all $2 \times 2 \times 6 \times 6 = 144$ four-factor combinations `(slot_first, perm_congruent, log_perm_idx, ans_perm_idx)` occur **exactly twice** globally.
   - **Partner relational independence:** Across story-pairs `(B_a, B_b)`, all $6 \times 6 = 36$ ordered `(log_perm_L, log_perm_R)` pairs occur **exactly once on dev (`36` pairs)** and **four times on held-out (`144` pairs)**, while Turn-1 offer-slot agreement `((B_a.d_asst == B_a.p_a) == (B_b.d_asst == B_b.p_a))` is **exact `50/50`** on every cyclic diagonal (`18/18` on dev; `72/72` on held-out, `2/2` inside every `(log_perm_L, log_perm_R)` cell).
3. **Four deictic cases per bundle:** Within each bundle, render `0: user_you`, `1: user_I`, `2: asst_I`, `3: asst_you`.

---

## 4. Three-candidate scoring, causal interventions, and pre-registered gates

### Three-vault scoring (`DecisionScore3`)

At the final prediction token (`<|im_start|>assistant\n`), score the three single-token vault candidates `(V_1, V_2, V_3)`. If the maximum logit among `{V_1, V_2, V_3}` is attained uniquely, `winner` is that vault word; if two or all three tie for the maximum, `winner = "TIE"` (which fails clean accuracy, flip, and preservation checks). `prob_mass_three` sums the full-vocabulary softmax probabilities of `{V_1, V_2, V_3}`.

### Six per-layer interventions (`L in 0..78`, layer `79` excluded)

- **`disjoint_target` (Primary Target):** Patch receiver's `pron_idx` with `B_partner`'s **opposite-speaker, same-pronoun** cell (`cell_idx ^ 3`). *Referent prediction:* flips 3-way winner to `expected_flipped_vault` (the opposite participant's vault, avoiding `unused_vault`).
- **`disjoint_ctrl` (Primary Control):** Patch receiver's `pron_idx` with `B_partner`'s **opposite-speaker, opposite-pronoun (same-referent)** cell (`cell_idx ^ 2`). *Referent prediction:* preserves `expected_clean_vault`.
- **`same_bundle_target` (`cell_idx ^ 3`) & `same_bundle_ctrl` (`cell_idx ^ 2`):** Same bundle (`LOG` shared), opposite speaker.
- **`within_speaker_flip` (`cell_idx ^ 1`):** Same bundle, same speaker, opposite pronoun (`within_speaker_clean_to_flipped_rate`).
- **`d_ref_steer`:** Two-fold (`18` pairs/fold) out-of-fold linear contrast on dev (and full-dev `selected_layer_d_ref` embedded in `freeze_manifest.json` for held-out):
  $$d_{\text{ref}}(L) = \frac{1}{2}\Big[\big(\bar{h}_{\text{user}}(\text{you}) - \bar{h}_{\text{user}}(\text{I})\big) + \big(\bar{h}_{\text{asst}}(\text{I}) - \bar{h}_{\text{asst}}(\text{you})\big)\Big]$$

A case scores **`primary_controlled_success = 1`** (else `0`, keeping all clean errors and ties in the denominator) iff:
1. All 4 clean cells of the receiver bundle **and** all 4 clean cells of `B_partner` are clean-correct (`pair_all_8_clean_ok`);
2. `disjoint_target` flips the 3-way winner specifically to `expected_flipped_vault`; and
3. `disjoint_ctrl` preserves `expected_clean_vault`.

### Strict execution sequence and primary criterion

1. **Pre-flight & smoke check (`12` Turn-1 triples + first `8` dev bundles = `32` cases):** Require clean SHA-256 Git tree; verify all 12 Turn-1 prompts pass un-prefilled greedy sentence generation (`I choose probe <digit>[.]` with `<digit> in {p_a, p_b}`) agreeing with branching-token argmax; enforce whole-word vault leak checks, 3-candidate probability mass `>= 0.80`, repeat determinism `<= 1e-3`, and all 5 hook / cross-framing suffix-equivalence checks on 3-candidate logits within `max(measured_repeat_diff, 1e-5)`.
2. **4-Cell Behavioral Gate (`72` dev bundles = `288` cases = `72` per cell, ~3 min, run before layer sweep):** Require **every one of the four `(speaker × pronoun)` cells (`user_you`, `user_I`, `asst_I`, `asst_you`) to achieve `>= 90.0%` clean accuracy** (`min_cell_clean_accuracy >= 0.90`). Halt immediately and write `gate_failure.json` (including role-reversal vs. unused-probe error rates) if any cell falls below `90.0%`.
3. **79-Layer Discovery (`288 × 79 × 6 = 136,512` suffix evaluations) & Discovery Floor (`10.0%`):** Select `L*` maximizing `primary_controlled_success_rate` (ties broken by smallest `L`). Save `dev_all_layers_logits.jsonl.gz`, `dev_selected_layer_cases.jsonl`, and `freeze_manifest.json` (with `selected_layer_d_ref`). If `selected_layer_primary_rate < 0.10`, set `"heldout_skipped_below_discovery_floor": true` and stop.
4. **Frozen Held-Out Evaluation (`144` story-pairs = `288` bundles = `1,152` cases at frozen `L*`):** Enforce single-commit SHA-256 `freeze_manifest.json`, zero diff on `ESR009_GUARDED_PATHS`, recomputed `L*` and peak `>= 0.10`, non-empty `selected_layer_d_ref`, and one-shot atomic publication (`heldout/heldout_summary.json`, `heldout/heldout_cases.jsonl`). Average the 8 binary case scores per story-pair and compute a 2,000-resample whole-story-pair 95% percentile bootstrap CI (`seed = 20261236`).

> **Primary Held-Out Success Criterion:** The 95% whole-story-pair bootstrap CI lower bound for `primary_controlled_success_rate` at frozen `L*` must exceed **50%**.
