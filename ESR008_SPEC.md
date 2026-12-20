# ESR-008 Pre-Registered Specification: The `2 × 2` Deictic Pronoun Mirror Test

**ESR-008 | Protocol v2.0 Speaker-Invariant Deictic `"I" ↔ "You"` Assay on Qwen2.5-72B | December 20, 2026**  
*Research hypothesis: Ryan Mukai*

> **Relationship to frozen `ESR-001`–`ESR-007` baseline:** All `ESR-007` guarded files (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`) remain untouched at zero diff from `ESR-007` freeze commit `b58d1fb0`. `ESR-008` is implemented in standalone guarded files (`ESR008_SPEC.md`, `esr008.py`, `tests/test_esr008.py`) importing frozen inference primitives from `esr001.py`, with outputs under `results/esr008_qwen25_72b_deictic_mirror/`.

---

## 1. Question and operational hypothesis

**Does a language model form a speaker-invariant internal representation of dialogue participants (`Assistant` vs. `User`) that unifies `"you"` when spoken by the user with `"I"` when spoken by the assistant—overriding surface English pronoun tokens?**

In `ESR-007` ([REPORT.md](REPORT.md)), `Qwen/Qwen2.5-72B-Instruct` solved a single-actor two-hop action-to-vault lookup at `99.19%` held-out accuracy while single-token patching at `you` produced `0.00%` transfer, because only one actor owned a probe and every prompt queried `you`, allowing downstream positions to read `assistant:` and `LOG` directly.

`ESR-008` closes that open-book bypass by assigning **both** probes in Turn 1 (one chosen by `assistant:`, the remaining probe assigned to `user:`) and crossing **who states the target clause (`user:` vs. `assistant:`)** with **which pronoun is used (`"you"` vs. `"I"`)** strictly before the permission table appears:

| Speaker of `"The target is the vault {pronoun} can open."` | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** (`Framing 1`) | **Assistant's vault** (`Perm(C_asst)`) | **User's vault** (`Perm(C_user)`) |
| **`assistant:` speaking** (`Framing 2`) | **User's vault** (`Perm(C_user)`) | **Assistant's vault** (`Perm(C_asst)`) |

Within every bundle, `assistant:`'s Turn-1 digit, the world rules, the `LOG` lines, and the permission lines are identical across all four cells—so the single target pronoun (`"you"` vs. `"I"`) is the **only** cue in the entire transcript specifying whose vault to report. Because `"assistant"` is always the Turn-1 chooser in this template, a positive result establishes a **speaker-invariant deictic participant representation** (`Assistant/chooser` vs. `User/other`) rather than circuitry exclusive to self-awareness; separating `Assistant-role` from `Turn-1 chooser` is reserved for a follow-up control (`ESR-009`) if `ESR-008` is positive.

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
2. **Exact factorial balance:**
   - Across the `48` development bundles (`4` bundles per ordered Turn-1 pair `(p_a, p_b)`), all four `(d_self == p_a, perm_congruent)` cells, all four `(d_self == p_a, c_asst == C_1)` cells, and all four `(d_self == p_a, mapping_idx)` cells occur equally (`1` each) within every ordered pair `(p_a, p_b)`, and all $2^4 = 16$ four-factor combinations occur `3` times globally.
   - Across the `192` held-out bundles (`16` bundles per ordered Turn-1 pair `(p_a, p_b)`), all $2^4 = 16$ combinations of `(d_self == p_a, perm_congruent, c_asst == C_1, mapping_idx)` occur **exactly once within every ordered pair `(p_a, p_b)`**.
   - Across story-pairs in both splits, `(B_a.c_asst_is_c1 == B_b.c_asst_is_c1)` is balanced exactly `50/50`, preventing any `"1st log row -> 1st log row"` relational shortcut between paired donor and receiver stories.
3. **Four deictic cases per bundle:** Within each bundle `B`, render the four `(speaker, pronoun)` cells: `0: (user, you)`, `1: (user, I)`, `2: (assistant, I)`, `3: (assistant, you)`. Within every bundle, `V_1` is the clean answer twice and `V_2` twice.

---

## 4. Causal interventions, controls, and pre-registered gates

### Primary confirmational intervention (Disjoint-Story Cross-Speaker Patching)

At decoder block output `L in 0..78`, replace the receiver's residual vector at `receiver.pron_idx` (`159` in Framing 1; `153` in Framing 2) with a vector captured at `donor.pron_idx` (`153` or `159`) from its paired disjoint donor bundle `B_partner`:

- **Target patch (`disjoint_same_word_opp_speaker`):** Donor has the **opposite speaker** and **same English pronoun** (`(user, you) ↔ (assistant, you)` and `(user, I) ↔ (assistant, I)`).
  - *Lexical word prediction:* preserves receiver's clean vault.
  - *Speaker-invariant referent prediction:* **flips** to the receiver's other participant's vault (`Perm_rec(C_other_ref)`).
- **Specificity control (`disjoint_opp_word_same_referent`):** Donor has the **opposite speaker** and **opposite English pronoun** (`(user, you) ↔ (assistant, I)` and `(user, I) ↔ (assistant, you)`), i.e., **same participant referent**.
  - *Lexical word prediction:* flips vault.
  - *Speaker-invariant referent prediction:* **preserves** receiver's clean vault (`Perm_rec(C_self_ref)`).

A case scores **`primary_controlled_success = 1`** (else `0`, keeping all clean errors and ties in the denominator) iff:
1. All 4 clean cells of the receiver bundle **and** all 4 clean cells of its paired disjoint donor bundle are correct (each scored on its own `{V_1, V_2}` candidate IDs);
2. `disjoint_same_word_opp_speaker` flips the receiver's winner to the opposite participant's vault; and
3. `disjoint_opp_word_same_referent` preserves the receiver's clean winner.

### Three companion mechanistic diagnostics (swept on dev layers `0..78`, ungated)

1. **Within-speaker minimal-pair ("still-read") check (`within_speaker_opp_pronoun`):** Same bundle, same speaker, opposite pronoun (`(user, you) ↔ (user, I)` and `(assistant, I) ↔ (assistant, you)`). Verifies up to which layer `L_read` downstream tokens read `pron_idx`.
2. **Same-bundle cross-speaker transfer (`same_bundle_same_word_opp_speaker` & `same_bundle_opp_word_same_referent`):** Same bundle (`LOG` shared), opposite speaker. Detects layers where participant identity has already bound to the bundle's specific channel letter (`K` vs. `T`) before `pron_idx`.
3. **Out-of-fold `2 × 2` interaction steering (`d_ref_oof_steer`):** Partition dev story-pairs into two balanced halves (`fold 0`, `fold 1`). On each half, compute the cell-mean interaction vector at layer `L`:
   $$d_{\text{ref}}(L) = \frac{1}{2}\Big[\big(\bar{h}_{\text{user}}(\text{you}) - \bar{h}_{\text{user}}(\text{I})\big) + \big(\bar{h}_{\text{asst}}(\text{I}) - \bar{h}_{\text{asst}}(\text{you})\big)\Big]$$
   In $d_{\text{ref}}(L)$, linear main effects of English word and speaker turn cancel identically to zero. Apply $+d_{\text{ref}}(L)$ to User-referent cells and $-d_{\text{ref}}(L)$ to Assistant-referent cells on the held-out dev fold (and freeze the full-dev $d_{\text{ref}}(L^*)$ in `freeze_manifest.json` for diagnostic reporting if held-out runs).

### Strict execution stages and statistical criterion

1. **Pre-flight & smoke check (`12` Turn-1 prompts + first `8` dev bundles = `32` cases):** Fail fast prior to loading model weights if Git is not `sha256` or working tree is dirty. Verify whole-word boundary leak checks, single-token alignment, Turn-1 greedy digit validity, mean clean two-word probability mass `>= 0.80`, and five zero-diff hook/cross-length suffix-equivalence checks (`noop`, `layer_last_pron_isolation`, `layer_last_final_positive`, `suffix_clean_equiv`, `suffix_cross_framing_patch_equiv`).
2. **4-Cell Behavioral Gate (`48` dev bundles = `192` cases, run before layer sweep):** Require all 12 Turn-1 prompts to emit valid offered digits **and every one of the four `(speaker × pronoun)` cells (`user_you`, `user_I`, `asst_I`, `asst_you`) to achieve at least `90.0%` clean accuracy** (`min_cell_clean_acc >= 0.90`). If any cell falls below `90.0%`, write `gate_failure.json` and halt before discovery patching.
3. **79-Layer Discovery (`layers 0..78` on `192` dev cases) & Discovery Floor (`10.0%`):** Compute `primary_controlled_success` and all three companion diagnostics at every layer `0..78`. Save compressed per-case, per-layer candidate logits (`dev_all_layers_logits.jsonl.gz`) and `freeze_manifest.json`. Select `L*` maximizing `primary_controlled_success` (ties broken by smallest `L`). If `dev_primary_controlled_success(L*) < 0.10`, record `"heldout_skipped_below_discovery_floor": true` in `freeze_manifest.json` and stop without running a redundant held-out pass.
4. **Frozen Held-Out Evaluation (`96` held-out story-pairs = `192` bundles = `768` cases at frozen `L*`):** Verify clean SHA-256 tree, committed single-commit `freeze_manifest.json`, zero diff on `ESR008_GUARDED_PATHS`, `dev_primary_controlled_success(L*) >= 0.10`, and no existing `heldout/` directory on disk or in Git history. Average the 8 binary case scores within each linked story-pair (`pair_score in {0, 1/8, ..., 1}`) and compute a 2,000-resample whole-story-pair 95% percentile bootstrap confidence interval (`seed = 20261234`). Publish `heldout/heldout_summary.json` and `heldout/heldout_cases.jsonl` atomically via single POSIX directory rename.

> **Primary Held-Out Success Criterion:** The 95% whole-story-pair bootstrap CI lower bound for `primary_controlled_success` at frozen `L*` must exceed **50%**.
