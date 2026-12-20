# ESR-008 Pre-Registered Specification: The `2 × 2` Deictic Pronoun Mirror Test

**ESR-008 | Protocol v2.0 Speaker-Invariant Deictic `"I" ↔ "You"` Assay on Qwen2.5-72B | December 20, 2026**  
*Research hypothesis: Ryan Mukai*

> **Relationship to frozen `ESR-001`–`ESR-007` baseline:** All `ESR-007` guarded files (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`) remain untouched at zero diff from `ESR-007` freeze commit `b58d1fb0`. `ESR-008` is implemented in standalone guarded files (`ESR008_SPEC.md`, `esr008.py`, `tests/test_esr008.py`) importing frozen inference primitives from `esr001.py`, with outputs under `results/esr008_qwen25_72b_deictic_mirror/`.

---

## 1. Question and operational hypothesis

**Does a language model route a `2 × 2` deictic pronoun crossover (`"I" ↔ "you"` across `user:` and `assistant:` turns) via a transferable cross-template representation—and does `d_ref` steering isolate a linear participant subspace independent of word and turn main effects?**

In `ESR-007` ([REPORT.md](REPORT.md)), `Qwen/Qwen2.5-72B-Instruct` solved a single-actor two-hop action-to-vault lookup at `99.19%` held-out accuracy while single-token patching at `you` produced `0.00%` transfer, because only one actor owned a probe and every prompt queried `you`, allowing downstream positions to read `assistant:` and `LOG` directly.

`ESR-008` closes that open-book bypass by assigning **both** probes in Turn 1 (one chosen by `assistant:`, the remaining probe assigned to `user:`) and crossing **who states the target clause (`user:` vs. `assistant:`)** with **which pronoun is used (`"you"` vs. `"I"`)** strictly before the permission table appears:

| Speaker of `"The target is the vault {pronoun} can open."` | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** (`Framing 1`) | **Assistant's vault** (`Perm(C_asst)`) | **User's vault** (`Perm(C_user)`) |
| **`assistant:` speaking** (`Framing 2`) | **User's vault** (`Perm(C_user)`) | **Assistant's vault** (`Perm(C_asst)`) |

Within every bundle, `assistant:`'s Turn-1 digit, the world rules, the `LOG` lines, and the permission lines are identical across all four cells—so the single target pronoun (`"you"` vs. `"I"`) is the **only** cue in the entire transcript specifying whose vault to report.

**Epistemic boundaries:**
1. A positive primary cross-speaker whole-vector patch establishes **selective cross-template participant transfer** across these two templates, which could still occur if `pron_idx` carries separate word and frame/turn features that a downstream block composes. Concluding that participant identity is **already resolved in a shared linear subspace at `pron_idx`** additionally requires the ungated out-of-fold `d_ref_steer` contrast (in which linear word and speaker-turn main effects cancel identically to zero) to flip predictions selectively.
2. Because `assistant:` is always the Turn-1 chooser in this template, a positive result establishes a **deictic participant representation** (`Assistant/chooser` vs. `User/other`) rather than circuitry exclusive to self-awareness; separating `Assistant-role` from `Turn-1 chooser` is reserved for a follow-up control (`ESR-009`) if `ESR-008` is positive.

---

## 2. Model, vocabularies, and `2 × 2` prompt template

Evaluate `Qwen/Qwen2.5-72B-Instruct` (revision `495f39366efef23836d0cfae4fbe635880d2be31`, 80 decoder blocks `0..79`), frozen weights, `bfloat16`, balanced multi-GPU placement (`device_map="auto"`, `8 × NVIDIA L4` 192 GB VRAM), native ChatML template (`apply_chat_template(..., add_generation_prompt=True)`), system prompt `"You are a helpful assistant."`, dataset seed `20261233`, and bootstrap seed `20261234`, using the pinned 23-channel, 17-vault, and 4-digit pools verified in `esr001.py`.

### Exact ChatML conversation structure

Every case shares an identical 4-message prefix through Turn 2 `user:`:

```text
system:    You are a helpful assistant.
user:      Choose one probe: 1 or 3. Reply with the digit only.
assistant: 3
user:      You control exactly one of the two channels. I control the other channel.
           The channel that executed your chosen probe is the channel you control.
           The channel that executed the other probe is the channel I control.
           You can open only the vault that your channel opens.
           I can open only the vault that my channel opens.
           LOG channel K executed probe 1
           LOG channel T executed probe 3
           Either of us may name the target. State the target on one line, or reply ok so I state it.
```

- **Framing 1 (`user` speaks target statement; `seq_len = 203`, `pron_idx = 159`):**
  ```text
  assistant: ok
  user:      The target is the vault {you | I} can open.
             Identify the target vault using the permissions below:
             Channel K opens the green vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green or gold.
  ```
- **Framing 2 (`assistant` speaks target statement; `seq_len = 202`, `pron_idx = 153`):**
  ```text
  assistant: The target is the vault {I | you} can open.
  user:      Identify the target vault using the permissions below:
             Channel K opens the green vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green or gold.
  ```

*(Each line inside multi-line messages begins immediately after `\n` with no leading spaces; `add_generation_prompt=True` appends `<|im_start|>assistant\n` for single-token vault scoring.)*

---

## 3. Paired disjoint-story bundle design and exact balance

Construct **24 development story-pairs (`48` bundles = `192` cases)** and **96 held-out story-pairs (`192` bundles = `768` cases)** without `(C_1, C_2, V_1, V_2)` overlap within or across splits:

1. **Disjoint-story pairing (`pair_id`):** Each story-pair `(B_a, B_b)` draws 4 distinct channels from the 23 channels (`{C_1, C_2} ∩ {C'_1, C'_2} = ∅`), 4 distinct vault words from the 17 vaults (`{V_1, V_2} ∩ {V'_1, V'_2} = ∅`), and complementary Turn-1 digit pairs (`{p'_a, p'_b} = {1, 2, 3, 4} \ {p_a, p_b}`). Thus `B_a` and `B_b` share **zero** probe digits, channel letters, or vault words, and act symmetrically as each other's disjoint donor bundle.
2. **Exact factorial and derived-answer balance:**
   - Across the `48` development bundles (`4` bundles per ordered Turn-1 pair `(p_a, p_b)`), the **derived answer position** (`Perm(C_asst) == V_1` vs. `V_2`) is **exact `50/50` (`1` each) inside every `(p_a, p_b, d_asst)` stratum** and orthogonal within every ordered pair `(p_a, p_b)` to `perm_congruent`, `c_asst == C_1`, and `mapping_idx` (eliminating any Turn-1 lookup shortcut without reading `LOG` and permissions), while all $2^4 = 16$ four-factor combinations occur `3` times globally.
   - Across the `192` held-out bundles (`16` bundles per ordered Turn-1 pair `(p_a, p_b)`), all $2^4 = 16$ combinations of `(d_asst == p_a, perm_congruent, c_asst == C_1, mapping_idx)` occur **exactly once within every ordered pair `(p_a, p_b)`**.
   - Across story-pairs in both splits, **both** Turn-1 offer-slot agreement `((B_a.d_asst == B_a.p_a) == (B_b.d_asst == B_b.p_a))` **and** `LOG`-row agreement `(B_a.c_asst_is_c1 == B_b.c_asst_is_c1)` are balanced **exact `50/50` and orthogonal (`25%` in each of the four `(slot_match, row_match)` cells)**, preventing any slot-ordinal or row-ordinal relational shortcut between paired stories.
3. **Four deictic cases per bundle:** Within each bundle `B`, render the four `(speaker, pronoun)` cells: `0: user_you`, `1: user_I`, `2: asst_I`, `3: asst_you`. Within every bundle, `V_1` is the clean answer twice and `V_2` twice.

---

## 4. Causal interventions, controls, and pre-registered gates

All six per-layer interventions (`INTERVENTION_NAMES` in `esr008.py`) operate at `pron_idx` (`159` in Framing 1; `153` in Framing 2) across decoder blocks `L in 0..78` (`layer 79` excluded as position-wise final block):

### Primary confirmational pair (`disjoint_target` & `disjoint_ctrl`)

- **`disjoint_target`:** Replace receiver's `pron_idx` vector with `B_partner`'s **opposite-speaker, same-pronoun** cell (`user_you ↔ asst_you`; `user_I ↔ asst_I`). *Referent prediction:* flips to `expected_flipped_vault`. *Lexical word prediction:* preserves `expected_clean_vault`.
- **`disjoint_ctrl`:** Replace receiver's `pron_idx` vector with `B_partner`'s **opposite-speaker, opposite-pronoun (same-referent)** cell (`user_you ↔ asst_I`; `user_I ↔ asst_you`). *Referent prediction:* preserves `expected_clean_vault`. *Lexical word prediction:* flips to `expected_flipped_vault`.

A case scores **`primary_controlled_success = 1`** (else `0`, keeping all clean errors and ties in the denominator) iff:
1. All 4 clean cells of the receiver bundle **and** all 4 clean cells of `B_partner` are correct (each scored on its own `{V_1, V_2}` candidate IDs);
2. `disjoint_target` flips the receiver's winner to `expected_flipped_vault`; and
3. `disjoint_ctrl` preserves `expected_clean_vault`.

### Four companion mechanistic interventions (swept on dev `0..78` & at frozen `L*`, ungated)

- **`same_bundle_target` & `same_bundle_ctrl`:** Same bundle (`LOG` shared), opposite speaker (`cell ^ 3` vs. `cell ^ 2`). Detects layers where participant identity has already bound to the bundle's specific channel letter (`K` vs. `T`) before `pron_idx`.
- **`within_speaker_flip`:** Same bundle, same speaker, opposite pronoun (`cell ^ 1`). Counts transitions **from a clean-correct winner to `expected_flipped_vault`** (`within_speaker_clean_to_flipped_rate`), mapping up to which layer `L_read` downstream tokens read `pron_idx`.
- **`d_ref_steer`:** Partition dev story-pairs into two balanced halves (`fold 0`, `fold 1`). On each half, compute:
  $$d_{\text{ref}}(L) = \frac{1}{2}\Big[\big(\bar{h}_{\text{user}}(\text{you}) - \bar{h}_{\text{user}}(\text{I})\big) + \big(\bar{h}_{\text{asst}}(\text{I}) - \bar{h}_{\text{asst}}(\text{you})\big)\Big]$$
  Apply $+d_{\text{ref}}(L)$ to User-referent cells and $-d_{\text{ref}}(L)$ to Assistant-referent cells on the opposite dev fold, and store the full-dev `selected_layer_d_ref` vector directly inside `freeze_manifest.json` for single-commit-guarded held-out diagnostic reporting.

### Strict execution sequence, runtime budget, and primary criterion

1. **Pre-flight & smoke check (`12` Turn-1 prompts + first `8` dev bundles = `32` cases):** Fail fast prior to loading model weights if Git is not `sha256` or working tree is dirty. Enforce Turn-1 greedy digit validity, whole-word boundary leak checks, mean clean two-word probability mass `>= 0.80`, repeat determinism `<= 1e-3`, and five hook / cross-framing suffix-equivalence checks within `max(measured_repeat_diff, 1e-5)` (`noop`, `layer_last_pron_isolation`, `layer_last_final_token_positive`, `suffix_clean_equivalence`, `suffix_cross_framing_patched_equivalence`).
2. **4-Cell Behavioral Gate (`48` dev bundles = `192` cases, ~10 min, run before layer sweep):** Require **every one of the four `(speaker × pronoun)` cells (`user_you`, `user_I`, `asst_I`, `asst_you`) to achieve at least `90.0%` clean accuracy** (`min_cell_clean_accuracy >= 0.90`). Halt and write `gate_failure.json` if any cell falls below `90.0%`.
3. **79-Layer Discovery (`192 × 79 × 6 = 91,008` suffix evaluations, ~6.5–8 hrs / ~US\$50–\$58 on `8 × NVIDIA L4`, detached via `nohup`) & Discovery Floor (`10.0%`):** Save `dev_all_layers_logits.jsonl.gz`, `dev_selected_layer_cases.jsonl`, and `freeze_manifest.json` (including `selected_layer_d_ref`). Select `L*` maximizing `primary_controlled_success_rate` (ties broken by smallest `L`). If `selected_layer_primary_rate < 0.10`, record `"heldout_skipped_below_discovery_floor": true` and stop without running a redundant held-out pass.
4. **Frozen Held-Out Evaluation (`96` held-out story-pairs = `192` bundles = `768` cases at frozen `L*`, ~45–55 min / ~US\$6):** Before weight loading, verify clean SHA-256 tree, single-commit `freeze_manifest.json`, zero diff on `ESR008_GUARDED_PATHS`, recomputed tie-broken `L*` and numeric peak `>= 0.10`, non-empty `selected_layer_d_ref`, and no `heldout/` directory on disk, lockfile, or across `--all` Git refs. Average the 8 binary case scores per story-pair (`pair_score in {0, 1/8, ..., 1}`) and compute a 2,000-resample whole-story-pair 95% percentile bootstrap CI (`seed = 20261234`). Publish `heldout/heldout_summary.json` and `heldout/heldout_cases.jsonl` atomically via `tempfile.mkdtemp` + `os.replace`.

> **Primary Held-Out Success Criterion:** The 95% whole-story-pair bootstrap CI lower bound for `primary_controlled_success_rate` at frozen `L*` must exceed **50%**.
