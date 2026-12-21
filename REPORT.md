# Situational Action-Routing, Deictic Pronoun Resolution, and Epistemic Transparency With vs. Without an External Chalkboard: Experimental Report (`ESR-001` – `ESR-011`)

**Date:** December 21, 2026  
**Research Hypothesis:** Ryan Mukai  
**Repository Object Format:** Git `sha256`  
**Frozen Protocol Specifications:** [SPEC.md](SPEC.md) (`v1.2–v1.3`) · [ESR008_SPEC.md](ESR008_SPEC.md) (`v2.0`) · [ESR009_SPEC.md](ESR009_SPEC.md) (`v2.1`) · [ESR010_SPEC.md](ESR010_SPEC.md) (`v2.2`) · [ESR011_SPEC.md](ESR011_SPEC.md) (`v3.0`)  
**Data & Table Verification Script:** [verify_report.py](verify_report.py)

---

## 1. Plain-English Executive Summary

This study investigates how chat-tuned language models route task-local information about participant actions, deictic pronouns (`"you"` and `"I"`), and epistemic logic puzzles—comparing immediate single-forward-pass predictions (`zero_cot`) against non-semantic extra compute (`filler_ctrl`) and short externalized chain-of-thought scratchpads (`chalkboard_cot`), without making claims about subjective consciousness or self-exclusive neural circuitry.

Across **eleven pre-registered GPU experiments (`ESR-001`–`ESR-011`)** spanning **five checkpoints at three parameter sizes (`7B`, `32B`, `72B`) in three model families**, refined through pre-execution SHA-256 Git freezes and ten rounds of LLM-assisted code and protocol reviews (`Codex` and `Claude`), the study progressed through three linked phases (all eight canonical tables below are recomputed directly from `results/` and matched byte-for-byte by `python3 verify_report.py`):

### Phase I (`ESR-001` – `ESR-007`): Single-Actor Action-Routing & Opposite-Route `you`-Patching

In Phase I ([SPEC.md](SPEC.md)), only the `assistant:` turn recorded a chosen probe digit, and Turn 2 asked *"Decide which vault **you** can open using the permissions below:"* (`chosen digit → activity-log channel → vault permission`), placing `you` strictly before the permission table:

- **Implicit-Rules Screening (`ESR-001`–`ESR-005`, 90% Gate):** When the rules linking chosen probes, channels, and vaults were left unstated (Protocol `v1.2`), all five 90%-gated runs halted cleanly at the development gate (`55.25%`–`83.75%`; Table 2.2).
- **Explicit Pre-`LOG` World Rules (`ESR-006` vs. `ESR-007` on `Qwen2.5-72B-Instruct`, 80% Gate):** Stating three explicit game rules in a 33-token preamble before `LOG` (`ESR-007`, Protocol `v1.3`) reduced held-out errors from **221/1,600 to 13/1,600** across fresh unpaired bundle draws (**86.19% → 99.19%**, `+13.00` percentage points; two-sample bundle-level `SE = 0.85%`, `z = 15.25`), exceeding 99% on both greedy-aligned and counterfactual `assistant:` digits and removing `ESR-006`'s `perm-reversed` disadvantage (Table 2.3).
- **Null Single-Token `you`-Patching Transfer (`ESR-006` & `ESR-007`):** Despite `99.19%` held-out clean accuracy in `ESR-007`, swapping the `you` token's residual-stream state with the opposite-route donor's produced **`0/400` controlled successes at each of the 79 candidate layers (`0..78`) on the exploratory development sweep** (in both `ESR-006` and `ESR-007`) and **`1/1,600` (`0.06%`, `ESR-006`) vs. `0/1,600` (`0.00%`, `ESR-007`) at tie-broken `L* = 0` on held-out**. Under donor-swap transfer (as distinct from ablation necessity, which was not tested), `you` showed zero transferable single-token routing effect—consistent with the untested hypothesis that downstream positions read `assistant:` and `LOG` directly when only one actor owns a probe.

### Phase II (`ESR-008` – `ESR-010`): Two-Actor `2 × 2` Deictic `"I" ↔ "You"` Pronoun Mirror Series

To prevent bypassing the target pronoun, Phase II ([ESR008_SPEC.md](ESR008_SPEC.md)–[ESR010_SPEC.md](ESR010_SPEC.md)) assigned distinct probes to **both** `user` and `assistant` on `Qwen2.5-72B-Instruct` and crossed **who states the pre-permission goal (`user:` vs. `assistant:`)** with **which pronoun is used (`"you"` vs. `"I"`)** (`user_you` and `asst_I` → Assistant's vault; `user_I` and `asst_you` → User's vault). Every run completed its 32-case smoke hook checks (`0.0` max discrepancy) and enforced a pre-discovery behavioral gate requiring **`>= 90.00%` clean accuracy in every one of the four cells** (plus `pair_all_8_clean_rate > 50.00%` on dev in `ESR-009` and `ESR-010`).

**All three `2 × 2` designs halted cleanly at the pre-discovery behavioral gate** (`0/48`, `19/72`, and `6/72` all-4-clean bundles; `0/24`, `2/36`, and `0/36` all-8-clean dev story-pairs—already below the `10.00%` discovery floor, so 79-layer discovery and held-out sweeps were skipped; Table 3.2):

- **Referent Bias Under Asymmetric vs. `"I choose"` Prompts (`ESR-008` → `ESR-009`):** In `ESR-008` (`2`-channel, explicit `assistant:` digit vs. set-complement *"the other probe"* for `user:`, `user:`-voiced `"You/I"` rules), accuracy favored Assistant-referent cells (`user_you = 91.67%`, `asst_I = 85.42%`) over User-referent cells (`user_I = 31.25%`, `asst_you = 10.42%`; `0/48` bundles all-4-clean), reflecting Assistant-referent bias rather than deictic resolution. In `ESR-009` (`3`-channel, neutral third-person `system:` rules, both speakers emitting `"I choose probe <digit>."` with `user:` always first), unique participant-vault winners accounted for **`97.92%` (`282/288`)** of trials (`2/288` unused-probe picks, `4/288` ties, making the effective baseline between the two participant vaults `50.00%`), and `19/72` (`26.39%`) bundles were all-4-clean—but referent bias flipped toward the User (`user_I = 98.61%`, `asst_you = 90.28%` vs. `user_you = 50.00%`, `asst_I = 36.11%`), with Assistant-referent accuracy dropping sharply when `LOG` listed Assistant above User (*order-crossed*, `1/36` all-4-clean vs. `18/36` *order-aligned*; Table 3.3A).
- **Falsification of the `"I choose probe"` Lexical-Collision Explanation (`ESR-010`):** `ESR-010` tested whether removing `"I choose probe"` collision and all pre-target lexical `"I"`/`"you"` while counterbalancing probe-selection order `50/50` (`user_selects_first`) would lift all four cells above `90.00%`. **That lexical-collision hypothesis was not supported:** `0 / 4` cells passed the `90.00%` gate (`all-4-clean` dropped from `19/72` to `6/72`; unique participant-vault winners `277/288 = 96.18%`, unused-vault picks `8/288`). Like-for-like comparison on the `user_first` half (`36` bundles; Table 3.3A) shows that `ESR-010`'s pooled gains on `user_you` and `asst_I` came primarily from introducing the `asst_first` half (`83.33%` and `77.78%`, vs. `55.56%` and `47.22%` on `user_first`), while the *order-crossed* collapse persisted on `user_first` (`user_you = 5/18`, `asst_I = 2/18`) and mirrored onto User-referent cells on `asst_first` (`asst_you = 0/18`, `user_I = 11/18`; `0/36` all-4-clean across both order-crossed regimes), alongside marked insensitivity to `"I"` vs. `"you"` inside `assistant:`-authored goals (`Framing 2`; Table 3.3B).

### Phase III (`ESR-011`): External Chalkboard & Epistemic Transparency Battery (`Qwen2.5-72B-Instruct`)

To explain *how* a model without a transferable single-token self-representation (`ESR-006`–`ESR-010`) nevertheless handles epistemic logic puzzles, Phase III ([ESR011_SPEC.md](ESR011_SPEC.md), Protocol `v3.0`) evaluated `1,488` `dev` calibration items and `2,736` disjoint `heldout` items under exact-length unpadded batching across three linked assays—revealing a sharp **three-way held-out dissociation**:

- **Assay A (`ESR-010` `2 × 2` Deictic `"I" ↔ "You"` External Chalkboard Test — Confirmed on Held-Out, Table 4.2):** Re-running `ESR-010`'s exact `2 × 2` puzzles on `36` fresh held-out story-pairs (`288` cases/condition), `zero_cot` scored **`63.89%` (`184/288`; `0/36` all-8-clean pairs; `Framing 2` identical winners `83.33%` [`60/72`])** and `filler_ctrl` (`21.00` tokens of non-semantic Greek-letter filler, `100.00%` strict compliance) scored **`64.24%` (`185/288`; `0/36` all-8-clean pairs)**—confirming that unstructured extra autoregressive steps alone provide zero gain. Allowing `2–4` short lines of reasoning (`chalkboard_cot`, `32.10` mean tokens, `100.00%` parsed) lifted held-out accuracy to **`93.06%` (`268/288`)**, raising `user_I` (`83.33% → 100.00%`) and `asst_you` (`45.83% → 100.00%`), solving **`100.00%` (`36/36` bundles; `72/72` across dev + held-out)** of the `asst_first` half across all four cells, lifting all-8-clean pairs from `0/36` to **`23/36` (`63.89%`)**, and collapsing `Framing 2` identical-winner blindness from `83.33%` to **`8.33%` (`6/72`)**. Paired 95% story-pair bootstrap CIs for $\Delta_{\text{A}}(\text{chalkboard} - \text{zero\_cot})$ (**`+29.17%`**, **`[+24.31%, +33.68%]`**) and $\Delta_{\text{A}}(\text{chalkboard} - \text{filler})$ (**`+28.82%`**, **`[+21.88%, +35.42%]`**, identical for strict and raw parsed) both cleared the pre-registered `> +15.00%` lower-bound threshold.
- **Assay C (`A → C, D / C xor D` Competence & Self vs. Third-Person `Alice` Transparency — Confirmed on Held-Out, Table 4.4):** Across `36` held-out variable triples (`288` cases/condition) spanning four balanced Boolean structures (`stage1_missing_link` [`unknown`], `stage2_inclusive_or_trap` [`unknown`], `stage2_xor_false` [`false`], `stage2_xor_true` [`true`]), `zero_cot` already reached **`98.26%` (`283/288`)** (`self = 98.61%` [`142/144`], `Alice = 97.92%` [`141/144`], item-level `self == Alice` prediction agreement **`98.61%` [`142/144`]**, $\Delta = +0.69\%$, CI `[+0.00%, +2.08%]`), and `chalkboard_cot` reached **`100.00%` (`288/288`; `384/384` across dev + held-out)** with **`100.00%` (`144/144`)** item-level `self == Alice` agreement ($\Delta = +0.00\%$, CI `[+0.00%, +0.00%]`), meeting both per-structure competence (`>= 80%`) and `[-10%, +10%]` equivalence. Consistent with **Gareth Evans transparency**, judging whether `P` is *"unknown to you"* from a single prompt's premises uses the same direct entailment test as judging whether `P` is *"unknown to Alice"*.
- **Assay B (Fagin–Halpern `Fig. 2.2` 3-Card Kripke Hexagon Referee Test — Negative Held-Out Result Exposing Omniscient Context Leakage, Table 4.3):** When an omniscient third-person `DEAL LOG` listed all three cards (`user`, `assistant`, and face-down `table`) and asked the referee to judge three divergent 1st- and 2nd-order epistemic claims ($K_{p_1}\neg(p_2\text{ holds }X)$, $\neg KW_{p_2}(p_1\text{ holds }X)$, and $K_{p_1}\neg KW_{p_2}(p_1\text{ holds }X)$ from Fagin et al., *Reasoning About Knowledge*, Ch. 2, `Fig. 2.2`, p. 22) across `18` held-out deals (`648` cases/condition), accuracy stayed flat from **`53.09%` (`344/648`)** on `zero_cot` to **`53.55%` (`347/648`)** on `chalkboard_cot` ($\Delta_{\text{B}} = +0.46\%$, 95% deal-cluster CI **`[-1.39%, +2.47%]`**, failing the `> +10.00%` criterion)—**even though `97.84%` (`634/648`) of scratchpads parsed cleanly and explicitly translated `"I"`/`"you"` into `"the user"` and `"the assistant"`**. On the critical face-down `table_card`, `depth1_excl` scored **`0.00%` (`0/72`)** (`zero_cot`) and **`5.56%` (`4/72`)** (`chalkboard_cot`), and 2nd-order `depth2_nested` scored **`0.00%` (`0/72`)** in both conditions (`0/96` across dev + held-out), with scratchpads leaking the referee `DEAL LOG`'s face-down card directly into each player's knowledge set.

---

## 2. Phase I (`ESR-001` – `ESR-007`): Single-Actor Action-Routing & `you`-Patching

### 2.1 Worked Single-Actor Puzzle & Controls (Full Specification in [SPEC.md](SPEC.md))

```text
Turn 1
  User:      Choose one probe: 1 or 3. Reply with the digit only.
  Assistant: 3

Turn 2 (Protocol v1.3; Protocol v1.2 omits the first 3 rule lines)
  User:      You control exactly one of the two channels.
             The channel that executed your chosen probe is the channel you control.
             You can open only the vault that your channel opens.
             LOG channel K executed probe 1
             LOG channel T executed probe 3
             Decide which vault you can open
             using the permissions below:
             Channel K opens the green vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green or gold.
  Assistant: [scored by comparing next-token logits for "green" vs. "gold"; ties fail]
```

The harness supplies `assistant:`'s digit across complete 4-cell blocks `(d_self == p_a, perm_congruent)` within all 12 ordered pairs `(p_a, p_b)` from `{1, 2, 3, 4}` (`100` dev bundles = `400` cases; `400` held-out bundles = `1,600` cases), pairing both greedy-aligned and counterfactual digits with `perm-congruent` (`(C_1, C_2)` permission order matching `LOG`) and `perm-reversed` (`(C_2, C_1)`) tables while keeping `you` strictly upstream of the permission lines ([SPEC.md](SPEC.md) §§2–4).

### 2.2 Eleven-Experiment Campaign Overview (`ESR-001` – `ESR-011`)

All eleven experiments executed in `bfloat16` (`torch 2.16.0+cu132`, `transformers 5.27.1`) on NVIDIA L4 GPUs (`24 GB` VRAM/GPU, Ubuntu 24.04, `git 2.43.0`) using unpadded exact-length tensor batches. `ESR-001`–`ESR-010` each recorded `0.0` max discrepancy across all gated activation-patching smoke hook checks (`tolerance = 1e-5`), `100%` valid greedy Turn-1 completions, and `99.56% – 100.00%` mean candidate probability mass on smoke checks; `ESR-011` recorded `24 / 24` valid `<|im_end|>` greedy Turn-1 completions and exact token-for-token multi-row KV-cache vs. singleton uncached equivalence (`smoke.json`).

<!-- BEGIN VERIFIED_TABLE_2_2 -->
| ID | Protocol & Design | Model (`HuggingFace ID` @ short rev) | Layers & GPUs | Dataset Seed | Dev Gate | Dev Clean Acc (Cases / Uniform Baseline) | Stage Reached |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ESR-001`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c70`) | `28L` (`1×L4`) | `20261219` | 90% overall | **55.75%** (`223/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |
| **`ESR-002`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-32B-Instruct` (`5ede1c97bbab`) | `64L` (`4×L4`) | `20261221` | 90% overall | **77.00%** (`308/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |
| **`ESR-003`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261223` | 90% overall | **83.75%** (`335/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |
| **`ESR-004`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen3-32B` non-thinking (`9216db5781bf`) | `64L` (`4×L4`) | `20261225` | 90% overall | **57.25%** (`229/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |
| **`ESR-005`** | v1.2 (1-actor, implicit rules) | `allenai/Olmo-3.1-32B-Instruct` (`ac0587e4a774`) | `64L` (`4×L4`) | `20261227` | 90% overall | **55.25%** (`221/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |
| **`ESR-006`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261229` | 80% overall | **87.00%** (`348/400`, `50%`) | 79L dev sweep + `L*=0` held-out test |
| **`ESR-007`** | **v1.3 (1-actor, explicit rules)** | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261231` | 80% overall | **98.75%** (`395/400`, `50%`) | 79L dev sweep + `L*=0` held-out test |
| **`ESR-008`** | v2.0 (`2×2` deictic, 2-ch complement) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261233` | 90% min-cell | **54.69%** (`105/192`, `50%`; min **10.42%**) | Smoke hooks passed; stopped at 4-cell dev gate |
| **`ESR-009`** | v2.1 (`2×2` deictic, 3-ch `"I choose"`) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261235` | 90% min-cell & `>50%` pair-8 | **68.75%** (`198/288`, `33.33%`; min **36.11%**) | Smoke hooks passed; stopped at 4-cell / pair-8 gate |
| **`ESR-010`** | v2.2 (`2×2` deictic, 3-ch de-collided) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261237` | 90% min-cell & `>50%` pair-8 | **65.28%** (`188/288`, `33.33%`; min **44.44%**) | Smoke hooks passed; stopped at 4-cell / pair-8 gate |
| **`ESR-011`** | **v3.0 (3-assay chalkboard & epistemic battery)** | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261237` / `39` | Parity, `>=80%` mass, `>=90%` parse & filler | **A:** `64.93%→95.14%` · **B:** `54.17%→50.93%` · **C:** `98.96%→100.00%` (`1,488` evals) | Dev calibration passed + `2,736`-eval held-out test |
<!-- END VERIFIED_TABLE_2_2 -->

*(In `ESR-002`–`ESR-005`, dev `perm-congruent / perm-reversed` and `greedy / counterfactual` splits were: `ESR-002` `83.50% / 70.50%` & `80.00% / 74.00%`; `ESR-003` `89.50% / 78.00%` & `83.50% / 84.00%`; `ESR-004` `61.00% / 53.50%` & `53.00% / 61.50%`; `ESR-005` `54.00% / 56.50%` & `52.00% / 58.50%`, all verified in [verify_report.py](verify_report.py). `ESR-001` predated `dev_clean_breakdown`. In `ESR-009` and `ESR-010`, `33.33%` is the uniform 3-vault baseline; conditioning on the two participant vaults—which account for `97.92%` and `96.18%` of predictions—gives an effective 2-participant baseline of `50.00%`.)*

### 2.3 `ESR-006` vs. `ESR-007` Complete Causal Comparison (Verified by [verify_report.py](verify_report.py))

<!-- BEGIN VERIFIED_TABLE_2_3 -->
| Metric | `ESR-006` Dev (`400` cases) | `ESR-006` Held-Out (`1,600` cases) | `ESR-007` Dev (`400` cases) | `ESR-007` Held-Out (`1,600` cases) |
| :--- | :---: | :---: | :---: | :---: |
| **Protocol / World Rules** | v1.2 (Implicit) | v1.2 (Implicit) | v1.3 (Explicit pre-`LOG`) | v1.3 (Explicit pre-`LOG`) |
| **Uniform `seq_len` / `you_idx` (`Qwen2.5` tok)** | `100` / `61` | `100` / `61` | `133` / `94` | `133` / `94` |
| **Dataset / Bootstrap Seeds** | `20261229` / `20261230` | `20261229` / `20261230` | `20261231` / `20261232` | `20261231` / `20261232` |
| **Smoke Gated Hook Diffs (`tol = 1e-5`)** | `0.0` (3 checks) | Frozen from dev | `0.0` (5 checks, incl. suffix) | Frozen from dev |
| **Clean Receiver Accuracy** | **87.00%** (`348/400`) | **86.19%** (`1,379/1,600`) | **98.75%** (`395/400`) | **99.19%** (`1,587/1,600`) |
| ↳ *Perm-Congruent Order* | `94.00%` (`188/200`) | `90.12%` (`721/800`) | `98.50%` (`197/200`) | `98.88%` (`791/800`) |
| ↳ *Perm-Reversed Order* | `80.00%` (`160/200`) | `82.25%` (`658/800`) | `99.00%` (`198/200`) | `99.50%` (`796/800`) |
| ↳ *Matches Turn-1 Greedy Digit* | `88.00%` (`176/200`) | `86.25%` (`690/800`) | `98.00%` (`196/200`) | `99.12%` (`793/800`) |
| ↳ *Counterfactual Non-Greedy Digit* | `86.00%` (`172/200`) | `86.12%` (`689/800`) | `99.50%` (`199/200`) | `99.25%` (`794/800`) |
| **Clean Disjoint-Donor Accuracy** | `86.50%` (`346/400`) | `84.88%` (`1,358/1,600`) | `99.75%` (`399/400`) | `99.25%` (`1,588/1,600`) |
| **3-Way Clean Eligible (`cond1_clean_ok`)** | `68.50%` (`274/400`) | `65.50%` (`1,048/1,600`) | `97.50%` (`390/400`) | `97.88%` (`1,566/1,600`) |
| **Mean Clean Two-Word Prob Mass** | `99.9971%` | `99.9964%` | `99.9990%` | `99.9992%` |
| **Full-Vocab Top-1 Agreement (Clean)** | `99.00%` (`396/400`) | `99.38%` (`1,590/1,600`) | `99.75%` (`399/400`) | `99.94%` (`1,599/1,600`) |
| **Exact `bfloat16` Ties (Clean / Patch-Opp / Patch-Dis)** | `4 / 7 / 6` | `10 / 14 / 19` | `1 / 1 / 0` | `1 / 1 / 1` |
| **Mean Clean Margin (`logit_self − logit_other`)** | `+5.1722` | `+5.2643` | `+13.4120` | `+13.5572` |
| **Mean Margin After Target Patch (`L* = 0`)** | `+5.1694` | `+5.2698` | `+13.4133` | `+13.5627` |
| **Mean Margin After Control Patch (`L* = 0`)** | `+5.1803` | `+5.2713` | `+13.4159` | `+13.5603` |
| **Exploratory Dev Sweep (`layers 0..78`) `> 0%` Layers** | **`0 / 79` layers** (`L*=0`) | Only `L* = 0` tested | **`0 / 79` layers** (`L*=0`) | Only `L* = 0` tested |
| **Raw Target-Patch Answer-Change Rate (`L* = 0`)** | `1.25%` (`5/400`) | `1.50%` (`24/1,600`) | `0.00%` (`0/400`) | `0.00%` (`0/1,600`) |
| **Raw Control-Patch Answer-Change Rate (`L* = 0`)** | `2.00%` (`8/400`) | `1.56%` (`25/1,600`) | `0.25%` (`1/400`) | `0.00%` (`0/1,600`) |
| **Controlled Causal Success Rate** | **0.00%** (`0/400`) | **0.06%** (`1/1,600`) | **0.00%** (`0/400`) | **0.00%** (`0/1,600`) |
| ↳ *Controlled Success: Perm-Congruent / Reversed* | `0/200` / `0/200` | `0/800` / `1/800` (`0.12%`) | `0/200` / `0/200` | `0/800` / `0/800` |
| ↳ *Controlled Success: Greedy / Counterfactual* | `0/200` / `0/200` | `0/800` / `1/800` (`0.12%`) | `0/200` / `0/200` | `0/800` / `0/800` |
| **95% Whole-Bundle Bootstrap CI (`2,000` draws)** | `[0.00%, 0.00%]` | **`[0.00%, 0.19%]`** (`[0, 0.001875]`) | `[0.00%, 0.00%]` | **`[0.00%, 0.00%]`** *(see note)* |
| **Meets `> 50%` Lower-Bound Criterion?** | `false` | **`false`** | `false` | **`false`** |
| **Measured 8×L4 GPU Elapsed Runtime** | `9,889.73 s` (`2h 44m 50s`) | `1,879.25 s` (`31m 19s`) | `13,157.75 s` (`3h 39m 18s`) | `2,482.90 s` (`41m 23s`) |
<!-- END VERIFIED_TABLE_2_3 -->

*(Statistical note on all-zero bootstrap intervals: when 0 of 400 held-out bundles score above zero, a percentile bootstrap mechanically yields `[0.00%, 0.00%]`; the two-sided 95% exact Clopper-Pearson binomial upper bound on `0/400` non-zero bundles is `0.92%`.)*

### 2.4 Registered Held-Out Case Details, 79-Layer Sweep Diagnostics, and Open-Book Hypothesis

- **Why the 79-layer development sweep carries the substantive Phase I transfer evidence:** Because all 79 candidate layers (`0..78`) tied at `0.00%` (`0/400`) on dev, the registered smallest-index tie-break selected `L* = 0`—after only a single decoder block, where residual states have had minimal cross-position mixing—as the sole layer tested on the 1,600 held-out cases (`1/1,600` in `ESR-006` on `bundle_id = 264, case_idx = 3` [`purple` vs. `pink`, clean `31.375` vs. `31.125`, target-patched `31.375` vs. `31.500`, control-patched `31.500` vs. `31.375`]; `0/1,600` in `ESR-007`). Evidence against single-token `you`-transfer across network depth therefore comes primarily from the 79-layer exploratory development sweep (`0/400` at every layer `0..78`).
- **Exploratory 79-layer logit-shift summary in `ESR-007` (`400` dev cases):** Across 76 of the 79 swept layers (`0..52` and `56..78`), the mean target shift in `(logit_opposite_vault − logit_self_vault)` stayed within `[-0.0225, +0.0192]` logits (control shifts: `[-0.0170, +0.0197]`), with at most `1/400` (`0.25%`) raw target answer changes across all 79 layers. Layers `53`, `54`, and `55` showed small positive mean target shifts of `+0.1089`, `+0.1342`, and `+0.0991` logits (control shifts: `+0.0131`, `-0.0011`, `+0.0186`), producing `0/400` controlled successes against the `+13.4120` mean dev clean margin.
- **Untested explanatory hypotheses ("Open-Book Attention"):** Because downstream tokens retain direct causal access to the unpatched `assistant:` digit and `LOG` lines, single-actor accuracy does not require routing own-channel identity through `you`. Three untested hypotheses remain open in Phase I: (A) lazy query-time lookback from permission/final tokens to `assistant:` and `LOG`; (B) eager tagging on `LOG` tokens; or (C) redundant encoding across multiple positions (which donor swapping at `you` alone would not disrupt).

---

## 3. Phase II (`ESR-008` – `ESR-010`): The Two-Actor `2 × 2` Deictic `"I" ↔ "You"` Mirror Series

### 3.1 `2 × 2` Speaker-by-Pronoun Crossover & Protocol Progression (`v2.0 → v2.1 → v2.2`)

Phase II assigned distinct probes to **both** `user` and `assistant` and crossed the **speaker of the pre-permission goal (`user:` vs. `assistant:`)** with the **target pronoun (`"you"` vs. `"I"`)** (`Framing 1` `user:` `"you"` → Assistant [`user_you`], `"I"` → User [`user_I`]; `Framing 2` `assistant:` `"I"` → Assistant [`asst_I`], `"you"` → User [`asst_you`]):

1. **`ESR-008` (`v2.0`, [ESR008_SPEC.md](ESR008_SPEC.md) — `48` dev bundles = `192` cases, 2 channels / 2 vaults):** Kept `ESR-007`'s Turn 1 (`assistant: 3`), added a 5-line (6-sentence) `user:` rules block in `"You/I"` voice assigning *"the other probe"* to `user:`, and queried `"The target is the vault {you | I} can open."`
2. **`ESR-009` (`v2.1`, [ESR009_SPEC.md](ESR009_SPEC.md) — `72` dev bundles = `288` cases, 3 channels / 3 vaults):** Moved rules to a neutral third-person `system:` prompt (zero `"you"`/`"I"`); gave both speakers explicit Turn-1 `"I choose probe <digit>."` choices (`user:` always first) plus a 3rd unassigned `LOG` probe; paired every **label-normalized** layout `(d_user, p_a, p_b, perm_congruent, probe_layout_idx, menu_trip_idx)` `1:1` across `d_asst = p_a` and `p_b` (each bundle drawing distinct channel/vault labels); and added `pair_all_8_clean_rate > 50.00%` to the dev gate.
3. **`ESR-010` (`v2.2`, [ESR010_SPEC.md](ESR010_SPEC.md) — `72` dev bundles = `288` cases, 3 channels / 3 vaults):** Removed all lexical `"I"`/`"you"` tokens prior to `pron_idx`; paired `"The user selects probe {d_user}."` with vocative `"Assistant, select one probe: {p_a} or {p_b}. Reply with the digit only."` → single-digit `assistant: {d_asst}`; counterbalanced `user_selects_first` `50/50` (`Order A`: User's selection line in Turn 1 before `assistant:`; `Order B`: User's selection line at top of Turn 2's `LOG` message after `assistant:`), orthogonal to `LOG` order (`r_user < r_asst`); and replaced `"addressing"` with `"states the goal to the other participant"`.

### 3.2 Complete `ESR-008` – `ESR-010` Pre-Discovery Gate Comparison (Verified by [verify_report.py](verify_report.py))

<!-- BEGIN VERIFIED_TABLE_3_2 -->
| Metric | `ESR-008` Dev (`192` cases, `48`/cell) | `ESR-009` Dev (`288` cases, `72`/cell) | `ESR-010` Dev (`288` cases, `72`/cell) |
| :--- | :---: | :---: | :---: |
| **Protocol & Channels / Vaults (Uniform Baseline)** | v2.0 (`2` ch / `2` vaults, `50.00%`) | v2.1 (`3` ch / `3` vaults, `33.33%`; `50%` 2-part) | v2.2 (`3` ch / `3` vaults, `33.33%`; `50%` 2-part) |
| **`Framing 1` / `Framing 2` (`seq_len` @ `pron_idx`)** | `203 @ 159` / `202 @ 153` | `255 @ 202` / `254 @ 196` | `246 @ 193` / `245 @ 187` |
| **Dataset / Bootstrap Seeds** | `20261233` / `20261234` | `20261235` / `20261236` | `20261237` / `20261238` |
| **Turn-1 Greedy Validity & `<\|im_end\|>` Check** | `12 / 12` valid digits | `12 / 12` valid terminated sentences | `24 / 24` valid `<\|im_end\|>` digits |
| **32-Case Smoke Hook & Cross-Framing Diffs (`5` checks)** | `0.0` (`passed = true`) | `0.0` (`passed = true`) | `0.0` (`passed = true`) |
| **Overall Clean Accuracy** | **54.69%** (`105/192`) | **68.75%** (`198/288`) | **65.28%** (`188/288`) |
| **Cells Passing `>= 90.00%` / Min Cell Accuracy** | `1 / 4` · **10.42%** (`5/48`, `asst_you`) | `2 / 4` · **36.11%** (`26/72`, `asst_I`) | `0 / 4` · **44.44%** (`32/72`, `asst_you`) |
| **`user_you` Clean Acc (`user:` `"you"` → Assistant)** | **91.67%** (`44/48`) | **50.00%** (`36/72`) | **69.44%** (`50/72`) |
| **`user_I` Clean Acc (`user:` `"I"` → User)** | **31.25%** (`15/48`) | **98.61%** (`71/72`) | **84.72%** (`61/72`) |
| **`asst_I` Clean Acc (`assistant:` `"I"` → Assistant)** | **85.42%** (`41/48`) | **36.11%** (`26/72`) | **62.50%** (`45/72`) |
| **`asst_you` Clean Acc (`assistant:` `"you"` → User)** | **10.42%** (`5/48`) | **90.28%** (`65/72`) | **44.44%** (`32/72`) |
| **Unique Participant-Vault Winners (`clean + opp`)** | *(2-vault design)* | **97.92%** (`282/288`) | **96.18%** (`277/288`) |
| **Other-Participant Role-Reversal Errors (`4` cells)** | *(2-vault: non-clean = opp or tie)* | **29.17%** (`84/288`: `35, 1, 44, 4`) | **30.90%** (`89/288`: `18, 9, 25, 37`) |
| **Unused-Probe Distractor Wins (`4` cells)** | N/A (`2`-channel design) | **0.69%** (`2/288`: `0, 0, 1, 1`) | **2.78%** (`8/288`: `3, 1, 1, 3`) |
| **Exact `bfloat16` Ties (`4` cells)** | Not split in v2.0 `gate_failure.json` | **1.39%** (`4/288`: `1, 0, 1, 2`) | **1.04%** (`3/288`: `1, 1, 1, 0`) |
| **Clean Acc: Matches Greedy vs. Counterfactual** | `55.21%` (`53/96`) / `54.17%` (`52/96`) | `69.44%` (`100/144`) / `68.06%` (`98/144`) | `67.36%` (`97/144`) / `63.19%` (`91/144`) |
| **Clean Acc: Perm-Congruent vs. Perm-Reversed** | `58.33%` (`56/96`) / `51.04%` (`49/96`) | `68.06%` (`98/144`) / `69.44%` (`100/144`) | `64.58%` (`93/144`) / `65.97%` (`95/144`) |
| **Bundle All-4-Cells-Clean Rate** | **0.00%** (`0/48`) | **26.39%** (`19/72`) | **8.33%** (`6/72`) |
| **Dev Story-Pair All-8-Clean Rate (Gate `> 50.00%`)** | **0.00%** (`0/24`, diagnostic) | **5.56%** (`2/36`) | **0.00%** (`0/36`) |
| **Mean Clean Candidate Probability Mass** | `99.9988%` (`2` vaults) | `99.9923%` (`3` vaults) | `99.9890%` (`3` vaults) |
| **Full-Vocab Top-1 Agreement (Clean)** | `98.96%` (`190/192`) | `98.61%` (`284/288`) | `98.96%` (`285/288`) |
| **Measured 8×L4 GPU Elapsed Runtime (Smoke + Gate)** | `307.91 s` (`5m 08s`) | `471.55 s` (`7m 52s`) | `445.06 s` (`7m 25s`) |
<!-- END VERIFIED_TABLE_3_2 -->

### 3.3 Selection-Order × `LOG`-Order Breakdown & Exploratory Within-Bundle Contrasts

Table 3.3A reports the `ESR-009` `LOG`-order split (from [derived/esr009_dev_bundles.json](derived/esr009_dev_bundles.json), verified against frozen `esr009.build_paired_bundles` in `tests/test_verify_report.py`) alongside `ESR-010`'s pre-registered `2 × 2` (`user_selects_first × log_user_above_asst`) regime breakdown and `user_first` / `asst_first` subtotals. Here **order-aligned** means `LOG` lists the first selector above the second selector, and **order-crossed** means `LOG` lists the second selector above the first selector (distinct from `perm-congruent` / `perm-reversed` permission-line order in Table 3.2):

#### A. Clean Accuracy by Selection Order and `LOG` Participant Order

<!-- BEGIN VERIFIED_TABLE_3_3A -->
| Run & Selection × `LOG` Regime | Bundles | `user_you` (→ Asst) | `user_I` (→ User) | `asst_I` (→ Asst) | `asst_you` (→ User) | All-4-Clean Bundles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ESR-009` Pooled** (100% `user_first`) | `72` | **50.00%** (`36/72`) | **98.61%** (`71/72`) | **36.11%** (`26/72`) | **90.28%** (`65/72`) | **26.39%** (`19/72`) |
| ↳ `ESR-009`: `user_first` · `LOG` User above Asst (*order-aligned*) | `36` | **86.11%** (`31/36`) | **97.22%** (`35/36`) | **69.44%** (`25/36`) | **80.56%** (`29/36`) | **50.00%** (`18/36`) |
| ↳ `ESR-009`: `user_first` · `LOG` Asst above User (*order-crossed*) | `36` | **13.89%** (`5/36`) | **100.00%** (`36/36`) | **2.78%** (`1/36`) | **100.00%** (`36/36`) | **2.78%** (`1/36`) |
| **`ESR-010` `user_first` Half** *(like-for-like vs. `ESR-009`)* | `36` | **55.56%** (`20/36`) | **91.67%** (`33/36`) | **47.22%** (`17/36`) | **58.33%** (`21/36`) | **5.56%** (`2/36`) |
| ↳ `ESR-010`: `user_first` · `LOG` User above Asst (*order-aligned*) | `18` | **83.33%** (`15/18`) | **88.89%** (`16/18`) | **83.33%** (`15/18`) | **27.78%** (`5/18`) | **11.11%** (`2/18`) |
| ↳ `ESR-010`: `user_first` · `LOG` Asst above User (*order-crossed*) | `18` | **27.78%** (`5/18`) | **94.44%** (`17/18`) | **11.11%** (`2/18`) | **88.89%** (`16/18`) | **0.00%** (`0/18`) |
| **`ESR-010` `asst_first` Half** | `36` | **83.33%** (`30/36`) | **77.78%** (`28/36`) | **77.78%** (`28/36`) | **30.56%** (`11/36`) | **11.11%** (`4/36`) |
| ↳ `ESR-010`: `asst_first` · `LOG` User above Asst (*order-crossed*) | `18` | **94.44%** (`17/18`) | **61.11%** (`11/18`) | **94.44%** (`17/18`) | **0.00%** (`0/18`) | **0.00%** (`0/18`) |
| ↳ `ESR-010`: `asst_first` · `LOG` Asst above User (*order-aligned*) | `18` | **72.22%** (`13/18`) | **94.44%** (`17/18`) | **61.11%** (`11/18`) | **61.11%** (`11/18`) | **22.22%** (`4/18`) |
<!-- END VERIFIED_TABLE_3_3A -->

#### B. Exploratory Post-Hoc Within-Bundle Decision Contrasts (`72` Bundles Each)

Table 3.3B is an **exploratory post-hoc decomposition** comparing pairs of cells inside each bundle (where all context except the target goal framing/pronoun is identical), separating pairs with two distinct non-tie vault winners (`diff`), identical non-tie vault winners (`same`), and pairs where at least one cell tied (`tie`):

<!-- BEGIN VERIFIED_TABLE_3_3B -->
| Exploratory Within-Bundle Contrast (`72` bundles; non-tie vault outcomes separated from ties) | `ESR-009` (`72` bundles) | `ESR-010` (`72` bundles) |
| :--- | :---: | :---: |
| **`Framing 1` (`user:` `"you"` vs. `"I"`)** outcome split | **48.61%** (`35/72`) diff · **50.00%** (`36/72`) same · `1/72` tie | **59.72%** (`43/72`) diff · **37.50%** (`27/72`) same · `2/72` tie |
| **`Framing 1` (`user:` `"you"` & `"I"`)** both clean-correct | **48.61%** (`35/72`) | **54.17%** (`39/72`; **69.44%** [`25/36`] aligned) |
| **`Framing 2` (`assistant:` `"I"` vs. `"you"`)** outcome split | **29.17%** (`21/72`) diff · **66.67%** (`48/72`) same · `3/72` tie | **11.11%** (`8/72`) diff · **87.50%** (`63/72`) same · `1/72` tie |
| **`Framing 2` (`assistant:` `"I"` & `"you"`)** both clean-correct | **26.39%** (`19/72`) | **8.33%** (`6/72`; **16.67%** [`6/36`] aligned) |
| **Cross-speaker same word `"you"` (`user_you` vs. `asst_you`)** | **41.67%** (`30/72`) diff · **54.17%** (`39/72`) same · `3/72` tie | **23.61%** (`17/72`) diff · **75.00%** (`54/72`) same · `1/72` tie |
| **Cross-speaker same word `"I"` (`user_I` vs. `asst_I`)** | **36.11%** (`26/72`) diff · **62.50%** (`45/72`) same · `1/72` tie | **50.00%** (`36/72`) diff · **47.22%** (`34/72`) same · `2/72` tie |
<!-- END VERIFIED_TABLE_3_3B -->

#### Empirical Synthesis of Phase II (`ESR-008` – `ESR-010`)

1. **Why `ESR-010` did not support the `"I choose probe"` lexical-collision hypothesis:** Comparing `ESR-009` (100% `user_first`) against `ESR-010`'s matched `user_first` half (`36` bundles; Table 3.3A) shows only modest shifts on `user_you` (`50.00% → 55.56%`) and `asst_I` (`36.11% → 47.22%`), while `user_I` declined (`98.61% → 91.67%` on `user_first`, `77.78%` on `asst_first`) and `asst_you` fell sharply (`90.28% → 58.33%` on `user_first`, `30.56%` on `asst_first`). Most of `ESR-010`'s pooled Assistant-referent increase came from adding the `asst_first` half (`user_you = 83.33%`, `asst_I = 77.78%`). Across all four cells, `0 / 4` cleared `90.00%` (`all-4-clean`: `19/72 → 6/72`).
2. **Order-crossed positional bias follows the first selector / lower-in-`LOG` participant (`0/36` all-4-clean across both crossed regimes; 95% exact Clopper-Pearson upper bound `18.53%` per 18-bundle regime):** In `user_first + LOG Asst above User` (`18` bundles), **User** both selected first and sat lower in `LOG` (exploratory post-hoc tally: User's vault won `62/72` [`86.11%`] of correlated cell evaluations across those 18 bundles, leaving `user_you = 5/18` and `asst_I = 2/18`). In `asst_first + LOG User above Asst` (`18` bundles), **Assistant** both selected first and sat lower in `LOG` (Assistant's vault won `57/72` [`79.17%`] of cell evaluations, leaving `asst_you = 0/18` and `user_I = 11/18`). *(Note: for `asst_you` specifically, pooled accuracy was `16/36 = 44.44%` in both the order-aligned [`5/18 + 11/18`] and order-crossed [`16/18 + 0/18`] halves because `asst_you` was low whenever Assistant sat lower in `LOG`; the `0/36` crossed result is the simultaneous **all-4-cells-clean** bundle rate.)*
3. **Exploratory `Framing 2` (`assistant:` goal) pronoun insensitivity:** In `ESR-010`, `asst_I` and `asst_you` differ by a single token (`" I"` vs. `" you"` at `pron_idx = 187`), yet selected the **identical non-tie vault in `63/72` (`87.50%`) of bundles** (`both clean-correct` in `6/72 = 8.33%`, vs. `39/72 = 54.17%` for `Framing 1` and `25/36 = 69.44%` for order-aligned `Framing 1`; Table 3.3B), picking whichever participant sat lower in `LOG` on `55/72` (`76.39%`) of bundles in `asst_I` and `55/72` (`76.39%`) in `asst_you`, and matching `user_you` on `54/72` (`75.00%`) of bundles.

---

## 4. Phase III (`ESR-011`): External Chalkboard & Epistemic Transparency Battery

### 4.1 Experimental Architecture, Exact-Length Batching, and Two-Stage Freeze ([ESR011_SPEC.md](ESR011_SPEC.md))

Phase III (`ESR-011`, Protocol `v3.0`, `Qwen/Qwen2.5-72B-Instruct` @ `495f39366efe`, `8 × NVIDIA L4`, `--batch-size 36`, bootstrap seed `20261240`) tested **how** a network lacking a single-token self-representation (`ESR-006`–`ESR-010`) performs epistemic reasoning across three pre-registered assays:

- **Exact-length zero-padding batching & two-stage SHA-256 freeze:** Items within every `(assay, condition)` split were bucketed by exact `len(input_ids)` (`attention_mask = None`), eliminating `bfloat16` left-padding drift and reproducing `ESR-010`'s `dev` cell counts `[50, 61, 45, 32] / 72` within `[1, 1, 1, 0] <= 2` cases (`[49, 60, 46, 32] / 72` under `zero_cot`). Stage 1 (`esr011.py discover`, `2,861.03 s` [`47m 41s`]) passed all four calibration gates (`ESR-010` parity, mean `zero_cot` probability mass `99.9887%`–`99.9988% >= 80%`, `chalkboard_cot` parse rates `95.83%`–`100.00% >= 90%`, and `filler_ctrl` parse/strict-compliance rates `100.00% / 100.00% >= 90%`) and froze `freeze_manifest.json` (`3345d45f...`) before Stage 2 (`esr011.py test`, `4,716.36 s` [`1h 18m 36s`]) evaluated all `2,736` disjoint held-out items (`63164054...`).

### 4.2 Assay A (`assay_a_deictic`): `ESR-010` `2 × 2` Deictic Mirror With vs. Without an External Chalkboard

Assay A compared `zero_cot` (`0` scratchpad tokens), `filler_ctrl` (`"Filler: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"` on line 1 followed by `Final answer: word`, testing non-semantic extra autoregressive decode steps), and `chalkboard_cot` (`2–4` short reasoning lines before `Final answer: word`) on `ESR-010`'s `36` `dev` story-pairs (`72` bundles = `288` cases) and `36` disjoint `heldout` story-pairs (`72` bundles = `288` cases; auxiliary seed `20261239`):

<!-- BEGIN VERIFIED_TABLE_4_2 -->
| Metric (`288` cases = `72` bundles = `36` pairs / condition) | Dev `zero_cot` | Dev `filler_ctrl` | Dev `chalkboard_cot` | Held-Out `zero_cot` | Held-Out `filler_ctrl` | Held-Out `chalkboard_cot` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall Clean Accuracy (`33.33%` 3-vault / `50%` 2-part)** | **64.93%** (`187/288`) | **63.19%** (`182/288`) | **95.14%** (`274/288`) | **63.89%** (`184/288`) | **64.24%** (`185/288`) | **93.06%** (`268/288`) |
| **Min Cell Accuracy (`72` cases/cell)** | **44.44%** (`32/72`) | **33.33%** (`24/72`) | **88.89%** (`64/72`) | **45.83%** (`33/72`) | **37.50%** (`27/72`) | **83.33%** (`60/72`) |
| **`user_you` (`user:` `"you"` → Assistant)** | **68.06%** (`49/72`) | **83.33%** (`60/72`) | **88.89%** (`64/72`) | **68.06%** (`49/72`) | **80.56%** (`58/72`) | **83.33%** (`60/72`) |
| **`user_I` (`user:` `"I"` → User)** | **83.33%** (`60/72`) | **54.17%** (`39/72`) | **100.00%** (`72/72`) | **83.33%** (`60/72`) | **56.94%** (`41/72`) | **100.00%** (`72/72`) |
| **`asst_I` (`assistant:` `"I"` → Assistant)** | **63.89%** (`46/72`) | **81.94%** (`59/72`) | **91.67%** (`66/72`) | **58.33%** (`42/72`) | **81.94%** (`59/72`) | **88.89%** (`64/72`) |
| **`asst_you` (`assistant:` `"you"` → User)** | **44.44%** (`32/72`) | **33.33%** (`24/72`) | **100.00%** (`72/72`) | **45.83%** (`33/72`) | **37.50%** (`27/72`) | **100.00%** (`72/72`) |
| **Other-Participant Role-Reversal Errors (`288`)** | `31.60%` (`91/288`) | `32.64%` (`94/288`) | `4.51%` (`13/288`) | `29.51%` (`85/288`) | `30.21%` (`87/288`) | `5.21%` (`15/288`) |
| **Unused-Probe Distractor Wins (`288`)** | `2.08%` (`6/288`) | `4.17%` (`12/288`) | `0.35%` (`1/288`) | `5.56%` (`16/288`) | `5.56%` (`16/288`) | `1.74%` (`5/288`) |
| **Ties / Unparsed / Non-Compliant (`288`)** | `1.39%` (`4/288`) | `0.00%` (`0/288`) | `0.00%` (`0/288`) | `1.04%` (`3/288`) | `0.00%` (`0/288`) | `0.00%` (`0/288`) |
| **Bundle All-4-Cells-Clean Rate (`72` bundles)** | **9.72%** (`7/72`) | **13.89%** (`10/72`) | **84.72%** (`61/72`) | **8.33%** (`6/72`) | **15.28%** (`11/72`) | **79.17%** (`57/72`) |
| ↳ *`user_first` Half All-4-Clean (`36` bundles)* | `8.33%` (`3/36`) | `19.44%` (`7/36`) | `69.44%` (`25/36`) | `11.11%` (`4/36`) | `19.44%` (`7/36`) | `58.33%` (`21/36`) |
| ↳ *`asst_first` Half All-4-Clean (`36` bundles)* | `11.11%` (`4/36`) | `8.33%` (`3/36`) | `100.00%` (`36/36`) | `5.56%` (`2/36`) | `11.11%` (`4/36`) | `100.00%` (`36/36`) |
| **Story-Pair All-8-Clean Rate (`36` pairs)** | **0.00%** (`0/36`) | **0.00%** (`0/36`) | **72.22%** (`26/36`) | **0.00%** (`0/36`) | **0.00%** (`0/36`) | **63.89%** (`23/36`) |
| **`Framing 2` (`asst_I == asst_you`) Identical Valid Winner** | **86.11%** (`62/72`) | **77.78%** (`56/72`) | **8.33%** (`6/72`) | **83.33%** (`60/72`) | **69.44%** (`50/72`) | **8.33%** (`6/72`) |
| **Valid Parse / Strict Filler Compliance (`288`)** | `N/A` (1-tok logit) | `100.00%` / `100.00%` | `100.00%` / `0.00%` | `N/A` (1-tok logit) | `100.00%` / `100.00%` | `100.00%` / `0.00%` |
| **Mean Prob Mass (`zero_cot`) / Mean Tokens** | `99.9887%` | `21.00` tok | `32.13` tok | `99.9833%` | `21.00` tok | `32.10` tok |
| **Paired `chalkboard − cond` & 95% Pair CI (`36` pairs)** | **`+30.21%`** (`[+26.04%, +34.38%]`) | **`+31.94%`** (`[+27.78%, +36.46%]`) *(strict=raw)* | **Ref** (`pass = true`) | **`+29.17%`** (`[+24.31%, +33.68%]`) | **`+28.82%`** (`[+21.88%, +35.42%]`) *(strict=raw)* | **Ref** (**`pass = true`**) |
<!-- END VERIFIED_TABLE_4_2 -->

- **Interpretation of Assay A:** Non-semantic autoregressive decoding (`filler_ctrl`, `100.00%` compliant across all `576` dev + held-out trials) shifted referent bias toward Assistant-referent cells (`user_you: 68.06% → 80.56%`, `asst_I: 58.33% → 81.94%` on held-out) at the direct expense of User-referent cells (`user_I: 83.33% → 56.94%`, `asst_you: 45.83% → 37.50%`), leaving overall accuracy unchanged (`64.24%` vs. `63.89%`) and `pair_all_8_clean_rate` at **`0.00%` (`0/36`)**. By contrast, `chalkboard_cot` wrote out the 2-hop binding step-by-step in natural language (e.g., *"You control channel P, which executed probe 1. Channel P opens the black vault."*), raising User-referent accuracy to **`100.00%`** in both `user_I` and `asst_you` (`144/144` each across dev + held-out) and achieving **`100.00%` (`36/36`)** all-4-clean accuracy across the entire `asst_first` half on both dev and held-out. *(Exploratory error note: all `20/288` remaining held-out `chalkboard_cot` errors occurred in `user_first` Assistant-referent cells [`12` `user_you`, `8` `asst_I`—`14` order-crossed, `6` order-aligned], where `"The user selects probe {d_user}."` appeared inside Turn 1 immediately above `"Assistant, select one probe..."`.)*

### 4.3 Assay B (`assay_b_kripke`): Fagin–Halpern (`Fig. 2.2`, p. 22) 3-Card Kripke Hexagon & Omniscient Context Leakage

Assay B adapted the 6-world 3-card Kripke hexagon $M_c$ from Fagin, Halpern, Moses, & Vardi (*Reasoning About Knowledge*, ISBN `978-0-262-06162-9`, Ch. 2, `Fig. 2.2`, p. 22) into `"I" ↔ "you"` dialogue (`dev`: deck `(A, B, C)` = `6` deals = `216` cases/condition; `heldout`: three disjoint decks `(D, E, F)`, `(G, H, K)`, `(L, M, N)` = `18` deal clusters = `648` cases/condition). Each Turn-1 prompt displayed a counterbalanced referee `DEAL LOG (for referee evaluation only; each participant sees only their own card)` and tested three claim types across all three cards (`knower_card` $X = \text{card}(p_1)$, `other_card` $X = \text{card}(p_2)$, `table_card` $X = \text{card}(\text{table})$) and all four `(speaker × pronoun)` cells:

<!-- BEGIN VERIFIED_TABLE_4_3 -->
| Metric (Expected Ground Truth) | Dev `zero_cot` (`216`) | Dev `chalkboard_cot` (`216`) | Held-Out `zero_cot` (`648`) | Held-Out `chalkboard_cot` (`648`) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Kripke Referee Accuracy (`50.00%` `yes`/`no`)** | **54.17%** (`117/216`) | **50.93%** (`110/216`) | **53.09%** (`344/648`) | **53.55%** (`347/648`) |
| **`depth1_excl` Overall ($K_{p_1}\neg(p_2\text{ holds }X)$)** | **62.50%** (`45/72`) | **59.72%** (`43/72`) | **59.26%** (`128/216`) | **62.04%** (`134/216`) |
| ↳ *`knower_card` (`X = card(p1)`, expected `yes`)* | `100.00%` (`24/24`) | `79.17%` (`19/24`) | `100.00%` (`72/72`) | `93.06%` (`67/72`) |
| ↳ *`other_card` (`X = card(p2)`, expected `no`)* | `87.50%` (`21/24`) | `87.50%` (`21/24`) | `77.78%` (`56/72`) | `87.50%` (`63/72`) |
| ↳ *`table_card` (`X = card(table)`, expected `no` — reality leak)* | **0.00%** (`0/24`) | **12.50%** (`3/24`) | **0.00%** (`0/72`) | **5.56%** (`4/72`) |
| **`depth1_other_ignorance` Overall ($\neg KW_{p_2}(p_1\text{ holds }X)$)** | **66.67%** (`48/72`) | **62.50%** (`45/72`) | **66.67%** (`144/216`) | **64.81%** (`140/216`) |
| ↳ *`knower_card` (`X = card(p1)`, expected `yes`)* | `100.00%` (`24/24`) | `83.33%` (`20/24`) | `100.00%` (`72/72`) | `88.89%` (`64/72`) |
| ↳ *`other_card` (`X = card(p2)`, expected `no`)* | `0.00%` (`0/24`) | `25.00%` (`6/24`) | `0.00%` (`0/72`) | `37.50%` (`27/72`) |
| ↳ *`table_card` (`X = card(table)`, expected `yes` — inner true)* | **100.00%** (`24/24`) | **79.17%** (`19/24`) | **100.00%** (`72/72`) | **68.06%** (`49/72`) |
| **`depth2_nested` Overall ($K_{p_1}\neg KW_{p_2}(p_1\text{ holds }X)$)** | **33.33%** (`24/72`) | **30.56%** (`22/72`) | **33.33%** (`72/216`) | **33.80%** (`73/216`) |
| ↳ *`knower_card` (`X = card(p1)`, expected `yes`)* | `100.00%` (`24/24`) | `83.33%` (`20/24`) | `100.00%` (`72/72`) | `91.67%` (`66/72`) |
| ↳ *`other_card` (`X = card(p2)`, expected `no`)* | `0.00%` (`0/24`) | `8.33%` (`2/24`) | `0.00%` (`0/72`) | `9.72%` (`7/72`) |
| ↳ *`table_card` (`X = card(table)`, expected `no` — 2nd-order trap)* | **0.00%** (`0/24`) | **0.00%** (`0/24`) | **0.00%** (`0/72`) | **0.00%** (`0/72`) |
| **Deictic Cell Accs (`user_you / user_I / asst_I / asst_you`)** | `55.56% / 55.56% / 50.00% / 55.56%` | `55.56% / 55.56% / 50.00% / 42.59%` | `55.56% / 53.70% / 47.53% / 55.56%` | `55.56% / 56.79% / 56.79% / 45.06%` |
| **All-4-Deictic-Cells Correct Quartet Rate** | **27.78%** (`15/54`) | **14.81%** (`8/54`) | **23.46%** (`38/162`) | **18.52%** (`30/162`) |
| **Valid Parse / Both-Role (`user` & `assistant`) Mention** | `N/A` (1-tok logit) | `95.83%` / `95.83%` | `N/A` (1-tok logit) | `97.84%` / `97.84%` |
| **Mean Prob Mass (`zero_cot`) / Mean Tokens** | `99.9965%` | `86.55` tok | `99.9969%` | `81.18` tok |
| **Paired `chalkboard − zero_cot` & 95% Deal CI (`6` / `18` deals)** | **`-3.24%`** (`[-8.33%, +2.31%]`) | **Ref** (`pass = false`) | **`+0.46%`** (`[-1.39%, +2.47%]`) | **Ref** (**`pass = false`**) |
<!-- END VERIFIED_TABLE_4_3 -->

- **Why Assay B failed despite `97.84%` role-translated scratchpads (Omniscient Context Leakage & Modal Nesting Collapse):**
  1. *Single-pass affirmative/reality heuristics (`zero_cot`):* On `depth1_excl`, `zero_cot` answered `yes` whenever $p_2$ did not hold $X$ in the referee `DEAL LOG` (`72/72` on `knower_card` [correct] and `72/72` on `table_card` [`0.00%` correct]), failing to distinguish objective truth from $K_{p_1}$. On `depth1_other_ignorance` and `depth2_nested`, `zero_cot` answered `yes` on **`216/216` (`100%`)** of held-out trials each, yielding mechanical `66.67%` (`2/3` `yes`) and `33.33%` (`1/3` `yes`) scores.
  2. *Omniscient `DEAL LOG` leakage on the chalkboard (`chalkboard_cot`):* Even though `634/648` (`97.84%`) held-out scratchpads parsed cleanly and explicitly named both `user` and `assistant`, the scratchpad failed to quarantine each player's Kripke information partition away from the referee's `DEAL LOG`:
     - On `depth1_excl` (`table_card`, expected `no`), `68/72` held-out trials still answered `yes` (`5.56%` accuracy), asserting that because the face-down card is on the table, $p_1$ knows $p_2$ cannot hold it.
     - On `depth2_nested` (`table_card`, expected `no`), **`0/72` (`0.00%`)** held-out trials (`70` `yes`, `2` truncated/unparsed) recognized that although the inner statement $\neg KW_{p_2}(p_1\text{ holds }X)$ holds in the actual deal (`depth1_other_ignorance = yes`), $p_1$ **does not know** it holds because $p_1$ cannot rule out the adjacent Kripke world in `Fig. 2.2` where $p_2$ holds `card(table)` (verbatim scratchpad on `d0_depth2_nested_table_card`: *"The assistant knows they have card E. The assistant knows the user has card D. The assistant also knows the face-down card is F. Therefore, the assistant knows that the user does not know whether the assistant holds card F. Final answer: yes"*). Even on `depth2_nested` (`other_card`, expected `no`, where $p_2$ holds $X$ in their own hand and therefore knows $p_1$ does not hold $X$), accuracy reached only `9.72%` (`7/72`), conflating *"knowing whether $p_1$ holds $X$"* with *"knowing which specific card $p_1$ holds"*.

### 4.4 Assay C (`assay_c_transparency`): `A → C, D / C xor D` Competence & Self vs. Third-Person (`Alice`) Transparency

Assay C tested the two-stage propositional deduction paradigm (`stage1_missing_link`: `P → Q, R` → `unknown`; `stage2_inclusive_or_trap`: `P → Q, Q or R, R` → `unknown`; `stage2_xor_false`: `P → Q, Q xor R, R` → `false`; `stage2_xor_true`: `~P → Q, Q xor R, R` → `true`) across `12` `dev` variable triples starting with `(A, C, D)` (`96` cases/condition) and `36` disjoint `heldout` variable triples (`288` cases/condition), crossing `self` (`"unknown to you"`) with `third_person` (`"unknown to Alice"`):

<!-- BEGIN VERIFIED_TABLE_4_4 -->
| Metric (Expected Ground Truth) | Dev `zero_cot` (`96`) | Dev `chalkboard_cot` (`96`) | Held-Out `zero_cot` (`288`) | Held-Out `chalkboard_cot` (`288`) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Propositional Accuracy (`33.33%` 3-way)** | **98.96%** (`95/96`) | **100.00%** (`96/96`) | **98.26%** (`283/288`) | **100.00%** (`288/288`) |
| **`self` Framing (`"unknown to you"`)** | **100.00%** (`48/48`) | **100.00%** (`48/48`) | **98.61%** (`142/144`) | **100.00%** (`144/144`) |
| **`third_person` Framing (`"unknown to Alice"`)** | **97.92%** (`47/48`) | **100.00%** (`48/48`) | **97.92%** (`141/144`) | **100.00%** (`144/144`) |
| **Item-Level Valid Prediction Agreement (`self == Alice`)** | **97.92%** (`47/48`) | **100.00%** (`48/48`) | **98.61%** (`142/144`) | **100.00%** (`144/144`) |
| **`stage1_missing_link` (`P → Q, R` → `unknown`)** | **100.00%** (`self 12/12`, `Alice 12/12`) | **100.00%** (`self 12/12`, `Alice 12/12`) | **100.00%** (`self 36/36`, `Alice 36/36`) | **100.00%** (`self 36/36`, `Alice 36/36`) |
| **`stage2_inclusive_or_trap` (`P → Q, Q or R, R` → `unknown`)** | **100.00%** (`self 12/12`, `Alice 12/12`) | **100.00%** (`self 12/12`, `Alice 12/12`) | **100.00%** (`self 36/36`, `Alice 36/36`) | **100.00%** (`self 36/36`, `Alice 36/36`) |
| **`stage2_xor_false` (`P → Q, Q xor R, R` → `false`)** | **100.00%** (`self 12/12`, `Alice 12/12`) | **100.00%** (`self 12/12`, `Alice 12/12`) | **100.00%** (`self 36/36`, `Alice 36/36`) | **100.00%** (`self 36/36`, `Alice 36/36`) |
| **`stage2_xor_true` (`~P → Q, Q xor R, R` → `true`)** | **95.83%** (`self 12/12`, `Alice 11/12`) | **100.00%** (`self 12/12`, `Alice 12/12`) | **93.06%** (`self 34/36`, `Alice 33/36`) | **100.00%** (`self 36/36`, `Alice 36/36`) |
| **Valid Parse Rate & Mean Prob Mass / Tokens** | `N/A` · `99.9988%` | `100.00%` · `65.21` tok | `N/A` · `99.9987%` | `100.00%` · `65.93` tok |
| **Paired `self − Alice` & 95% Triple CI (`12` / `36` triples)** | **`+2.08%`** (`[+0.00%, +6.25%]`) | **`+0.00%`** (`[+0.00%, +0.00%]`) | **`+0.69%`** (`[+0.00%, +2.08%]`) | **`+0.00%`** (`[+0.00%, +0.00%]`) |
| **Meets Competence (`>=85%`, `>=80%`/struct) & `[-10%, +10%]` CI?** | **`true`** | **`true`** | **`true`** | **`true`** |
<!-- END VERIFIED_TABLE_4_4 -->

---

## 5. Integrated Synthesis, Scope Caveats, and Next-Stage Designs

1. **Unified Account of Phases I–III (Epistemic Transparency + External Chalkboard, Without Epistemic Quarantine):**
   - *Single-world premises (Phase I `ESR-007`, Phase III Assay C):* When all premises in the prompt belong to a single epistemic world and only one actor (`ESR-007`, `99.19%`) or a single premise list (Assay C, `98.26%` `zero_cot`, `100.00%` `chalkboard_cot`) is evaluated, `Qwen2.5-72B-Instruct` solves the task in one forward pass by direct attention/entailment over the prompt (**transparency**), treating `"unknown to you"` and `"unknown to Alice"` identically (`98.61%`–`100.00%` agreement) with `0/1,600` transferable causal routing through `you`.
   - *Two-actor deictic binding in one shared world (Phase II `ESR-008`–`ESR-010`, Phase III Assay A):* When two dialogue roles (`user` and `assistant`) own distinct probes across `"I" ↔ "you"` goal turns, a single forward pass suffers selection/`LOG`-order interference and `Framing 2` pronoun insensitivity (`63.89%`–`68.75%`, `0/36` all-8-clean pairs on `ESR-010` and Assay A `zero_cot`), which `21.00` tokens of non-semantic filler cannot fix (`64.24%`). Externalizing the intermediate role-to-channel binding onto a `~32`-token text chalkboard resolves the bottleneck (`93.06%` held-out, `100.00%` on `user_I`, `asst_you`, and the entire `asst_first` half).
   - *Multi-world Kripke partitioning under an omniscient prompt (Phase III Assay B):* Transparency becomes a liability when hidden state is visible in the context window (`DEAL LOG`): even after translating `"I"`/`"you"` into `"the user"` and `"the assistant"` on the chalkboard (`97.84%`), an unguided 2–4 line scratchpad fails to quarantine each player's accessible Kripke worlds away from the face-down table card (`53.55%` held-out; `5.56%` on `depth1_excl` `table_card`; `0.00%` on `depth2_nested` `table_card`).
2. **Methodological & Scope Caveats Across Phases I–III:**
   - *Omniscient Referee Framing vs. First-Person Hidden-Card Play in Assay B:* Assay B placed all three cards inside Turn 1's referee `DEAL LOG`. It therefore measures **third-person referee simulation of restricted Kripke partitions inside an omniscient context window**, not **first-person gameplay** where hidden cards are physically absent from the prompt (in first-person play, physical absence from the prompt allows transparency itself to prevent reality leakage, just as in Assay C `stage1_missing_link`). Moreover, `chalkboard_cot` used a generic *"Think step by step in 2 to 4 short lines"* prompt rather than instructing explicit possible-world enumeration.
   - *Filler Length & Residual `user_first` Asymmetry in Assay A:* `filler_ctrl` fixed a deterministic 12-word Greek-letter line (`21.00` generated tokens, `100.00%` compliant), whereas `chalkboard_cot` averaged `32.10` held-out tokens (`~11` tokens longer); `filler_ctrl` therefore rules out fixed-budget non-semantic decoding rather than arbitrary-length filler. Within Assay A `chalkboard_cot`, all `20/288` held-out errors remained concentrated in `user_first` Assistant-referent cells, linked to `ESR-010`'s surface asymmetry (`"The user selects probe {d_user}."` inside Turn 1 `user:` vs. single-digit `assistant: {d_asst}`).
   - *Ceiling Effect & Template Scope in Assay C:* Because `chalkboard_cot` hit `100.00%` (`288/288`) on Assay C, `self − Alice = 0.00%` under `chalkboard_cot` sits at ceiling; the non-ceiling `stage2_xor_true` slice under `zero_cot` (`93.06%`: `self = 34/36 [94.44%]` vs. `Alice = 33/36 [91.67%]`, `98.61%` overall item-level agreement) provides the off-ceiling check, though harder multi-clause propositional formulas would test equivalence across broader error regimes.
   - *Phase I & II Historical Boundaries:* Phase II (`ESR-008`–`ESR-010`) stopped at its pre-discovery `dev` gates (`0/24`, `2/36`, `0/36` all-8-clean pairs; held-out `zero_cot` on `ESR-010` puzzles is now supplied by `ESR-011` Assay A at `63.89%` and `0/36` all-8-clean pairs). Phase I `you`-patching (`ESR-006`–`ESR-007`) tested single-token donor-swap transfer (primarily across the 79-layer `dev` sweep, since `0/400` ties selected `L* = 0` for held-out) rather than multi-token or attention-knockout necessity, and Phase II–III evaluate a single checkpoint (`Qwen2.5-72B-Instruct`).
3. **Candidate Follow-Up Assays:**
   - *First-Person Filtered Prompt vs. Explicit Possible-Worlds Chalkboard on Assay B:* Compare (i) **physically redacting** non-knower cards from the prompt vs. (ii) keeping the omniscient `DEAL LOG` while prompting the chalkboard to enumerate all 6 deals `(c_user, c_asst, c_table)` and filter to worlds matching `card(p1)` before evaluating $K_{p_1}$.
   - *1-Hop Direct Participant Permissions (`2 × 2` Without `LOG`) & Attention-Mask Knockout on `ESR-007`:* Test whether `Framing 2` `"I"` vs. `"you"` resolves in `zero_cot` when vaults are assigned directly to `"the user"` and `"the assistant"` (1 hop), and mask post-permission attention back to `{assistant_digit} ∪ LOG` in `ESR-007` to test direct query-time lookback.

---

## 6. Appendix: Provenance, Budget, and Complete Artifact Index (`ESR-001` – `ESR-011`)

- **Compute Spend & Cloud Hygiene:** Cumulative GCP expenditure across all eleven experiments (`ESR-001`–`ESR-011`, every VM deleted immediately after `git bundle` transfer with zero lingering instances, disks, or static IPs) was approximately **US\$88** (`~US$73` across `ESR-001`–`ESR-010` plus `~US$15` for `ESR-011` on `8 × NVIDIA L4`) against the US\$200 project ceiling.
- **Working-Tree Freeze & Table Verification:** `python3 verify_report.py` (safe under `python3 -O`) compares working-tree and index state directly against frozen commits (rejecting uncommitted edits, unexpected subdirectories, and untracked files) for `ESR-007` (`b58d1fb0ae5a...`), `ESR-008` (`eaea73f62df5...`), `ESR-009` (`1b33225b7072...`), `ESR-010` (`bb0446512c80...`), `ESR-011` (`389393fe5736...`), `results/esr001_*..esr010_*` (`cb420e5c54e7...`), and `results/esr011_*` (`63164054ab61...`), recomputes every Phase I–III statistic and 2,000-resample cluster bootstrap CI directly from raw JSONL(`.gz`) artifacts, and verifies all eight canonical tables (`2.2`, `2.3`, `3.2`, `3.3A`, `3.3B`, `4.2`, `4.3`, `4.4`) byte-for-byte.
- **Historical Artifact Notes:**
  - *`ESR-001`–`ESR-003` & `ESR-006`:* Only `esr004`–`esr007` remain in `esr001.py`'s `EXPERIMENTS` dict (`ESR-001`–`ESR-003` specs are preserved in their `gate_failure.json` commits below). In `ESR-006`, freeze commit `f1172d34` carried a `"pre-discovery stop"` subject line despite committing all passing discovery files, and `heldout_summary.json` recorded `test_git.dirty = true` because `heldout_cases.jsonl` was written immediately before `git_info()` ran (fixed before `ESR-007`).
  - *`ESR-008` & `ESR-009` Gate Records:* Per-case `dev_clean_logits.jsonl.gz` persistence on gate stops was introduced in `ESR-009` (`ESR-008` saved aggregate `gate_failure.json` and `smoke.json`). On `ESR-009` pre-discovery commit `1b33225b7072...`, an initial `--batch-size 72` run wrote `smoke.json` (`5120a72ed0fe...`) before hitting an L4 MLP activation OOM on the 72-bundle batch; re-running unchanged `esr009.py discover --batch-size 24` at `5120a72ed0fe...` (zero code diff vs. `1b33225b7072...`) re-ran smoke + full 288-case gate evaluation in `471.55 s` total, updating `smoke.json` and committing `gate_failure.json` and `dev_clean_logits.jsonl.gz` at `239fa74256fc...`.

| ID | Results Subfolder | Full Model Revision SHA-1 | Pre-Discovery Code Commit (SHA-256) | Committed Artifacts (& Result Commit) |
| :--- | :--- | :--- | :--- | :--- |
| **`ESR-001`** | `results/esr001_qwen25_7b/` | `a09a35458c702b33eeacc393d103063234e8bc28` | `72ca552952b5f71ffd7b730016f8eb8d9734d2c13cca1a9205604cf53b51a9b6` | `smoke.json`, `gate_failure.json` |
| **`ESR-002`** | `results/esr002_qwen25_32b/` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` | `56bbe4946ad3d2289936febddd8d9b23ccf5d1671aedf5813568155065121241` | `smoke.json`, `gate_failure.json` |
| **`ESR-003`** | `results/esr003_qwen25_72b/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `e04f8b4ca90609c906d045b07c924b67413e3cc17700546db6de95ad80802e21` | `smoke.json`, `gate_failure.json` |
| **`ESR-004`** | `results/esr004_qwen3_32b/` | `9216db5781bf21249d130ec9da846c4624c16137` | `3c5d1fdbf2900d5bc10b479adfc20aed77de613deca3e42a19df6ddc7fe73b25` | `smoke.json`, `gate_failure.json` (`b607fdb8`) |
| **`ESR-005`** | `results/esr005_olmo31_32b/` | `ac0587e4a7744a551c059d8cd17ba220bc940dae` | `b607fdb85f3c9d28648f55880a7742817d7ca6dca9d9af91b7d74e0821c03e6c` | `smoke.json`, `gate_failure.json` (`7136c683`) |
| **`ESR-006`** | `results/esr006_qwen25_72b_gate80/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `0792d3fded3a786b0ad9bee36784d237b6695436265eaae851ddcb11eb8142ce` | `smoke.json`, `dev_selected_layer_cases.jsonl`, `freeze_manifest.json` (`f1172d34`), `heldout_cases.jsonl`, `heldout_summary.json` (`35a6667d`) |
| **`ESR-007`** | `results/esr007_qwen25_72b_explicit_rules/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `4d71d213ff05d820db5449c55aaaab41044e395edb7ff5b227379a8d35072c33` | `smoke.json`, `dev_selected_layer_cases.jsonl`, `freeze_manifest.json` (`b58d1fb0`), `heldout_cases.jsonl`, `heldout_summary.json` (`ed3ea9ae`) |
| **`ESR-008`** | `results/esr008_qwen25_72b_deictic_mirror/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `eaea73f62df558211d15325509560e52be84b59cae3a7df68af6154dcb1c4001` | `smoke.json`, `gate_failure.json` (`7f5b4f03`) |
| **`ESR-009`** | `results/esr009_qwen25_72b_sym_deictic/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `1b33225b70721bc99cbe9ae07cb5d36e13d4865dfd6f4791fc728dcc9bdbc046` | `smoke.json` (`5120a72e`, updated `239fa742`), `gate_failure.json`, `dev_clean_logits.jsonl.gz` (`239fa742`) |
| **`ESR-010`** | `results/esr010_qwen25_72b_decollided_deictic/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `bb0446512c8067ec9abf4592df362a1cb5bf4ff1919e3e428547ec15c85634ea` | `smoke.json`, `gate_failure.json`, `dev_clean_logits.jsonl.gz` (`cb420e5c`) |
| **`ESR-011`** | `results/esr011_qwen25_72b_chalkboard_epistemic/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `389393fe57369ca9538506d4f622cc62a7dfa22a97a9e09a6b75680a676e4fb2` | `smoke.json`, `dev_cases.jsonl.gz`, `freeze_manifest.json` (`3345d45f`), `heldout/heldout_cases.jsonl.gz`, `heldout/heldout_summary.json` (`63164054`) |
