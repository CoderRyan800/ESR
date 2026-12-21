# Situational Action-Routing and Deictic Pronoun Resolution Without Chain-of-Thought: Experimental Report (`ESR-001` – `ESR-010`)

**Date:** December 20, 2026  
**Research Hypothesis:** Ryan Mukai  
**Repository Object Format:** Git `sha256`  
**Frozen Protocol Specifications:** [SPEC.md](SPEC.md) (`v1.2–v1.3`) · [ESR008_SPEC.md](ESR008_SPEC.md) (`v2.0`) · [ESR009_SPEC.md](ESR009_SPEC.md) (`v2.1`) · [ESR010_SPEC.md](ESR010_SPEC.md) (`v2.2`)  
**Data Verification Script:** [verify_report.py](verify_report.py)

---

## 1. Plain-English Executive Summary

This study investigates how chat-tuned language models route task-local information about participant actions and deictic pronouns (`"you"` and `"I"`) in immediate next-token predictions (zero chain-of-thought tokens), without making claims about subjective consciousness or self-exclusive neural circuitry.

Across **ten pre-registered GPU experiments (`ESR-001`–`ESR-010`)** spanning **five checkpoints at three parameter sizes (`7B`, `32B`, `72B`) in three model families**, refined through pre-execution SHA-256 Git freezes and eight rounds of independent peer review (`Codex` and `Claude`), the study progressed through two linked experimental phases:

### Phase I (`ESR-001` – `ESR-007`): Single-Actor Action-Routing & Single-Token `you`-Patching

In Phase I, only the `assistant:` turn recorded a chosen probe digit, and Turn 2 asked *"Decide which vault **you** can open using the permissions below:"* (`chosen digit → activity-log channel → vault permission`), placing `you` strictly before the permission table so future vault words could not leak backward:

- **Immediate-Scoring Screening Under Implicit Rules (`ESR-001`–`ESR-005`, 90% Development Gate):** Under Protocol v1.2 (where the rules connecting chosen probes, channels, and vaults were unstated), all five 90%-gated runs halted cleanly before causal discovery: `Qwen2.5-7B-Instruct` scored **55.75%**, `Olmo-3.1-32B-Instruct` **55.25%**, `Qwen3-32B` (non-thinking mode) **57.25%**, `Qwen2.5-32B-Instruct` **77.00%**, and `Qwen2.5-72B-Instruct` **83.75%** (**87.00%** on a second seed in `ESR-006` at an 80% gate).
- **Effect of Explicit Pre-`LOG` World Rules (`ESR-006` vs. `ESR-007` on `Qwen2.5-72B-Instruct`):** Reading the v1.2 prompt as a human revealed that three game rules—controlling one channel, identifying that channel via the executed probe, and opening only that channel's vault—were unstated. Adding a 33-token, three-sentence preamble stating those rules at the top of Turn 2 (`ESR-007`, Protocol v1.3) reduced held-out errors from **221/1,600 to 13/1,600** across fresh unpaired bundle draws (**86.19% → 99.19%**, `+13.00` percentage points; two-sample bundle-level `SE = 0.85%`, `z = 15.25`) and reached **98.75%** (`395/400`) on dev. Greedy-aligned (`793/800`) and counterfactual (`794/800`) `assistant:` digits both exceeded 99%, and the reversed-permission penalty seen in `ESR-006` (`82.25%` vs. `90.12%`) disappeared (`99.50%` vs. `98.88%`).
- **Null Single-Token `you`-Patching Transfer (`ESR-006` & `ESR-007`):** Despite `99.19%` held-out clean accuracy in `ESR-007` (`1,566/1,600` passing all three clean preconditions simultaneously), swapping the `you` token's residual-stream state with the opposite-route donor's yielded **`0/400` controlled successes at each of the 79 candidate layers (`0..78`) on dev** (in both `ESR-006` and `ESR-007`) and **`1/1,600` (`0.06%`, `ESR-006`) vs. `0/1,600` (`0.00%`, `ESR-007`) at tie-broken `L* = 0` on held-out**. Because only one actor owned a probe and every prompt queried `you`, downstream tokens could attend directly back to `assistant:` and `LOG` ("open-book attention"), proving **`you` is not a required single-token bottleneck** in the single-actor task.

### Phase II (`ESR-008` – `ESR-010`): Two-Actor `2 × 2` Deictic `"I" ↔ "You"` Pronoun Mirror Series

To close the open-book bypass, `ESR-008`–`ESR-010` assigned distinct probes to **both** `user` and `assistant` on `Qwen2.5-72B-Instruct` and crossed **who states the pre-permission target clause (`user:` vs. `assistant:`)** with **which pronoun is used (`"you"` vs. `"I"`)** (`user_you` and `asst_I` → Assistant's vault; `user_I` and `asst_you` → User's vault). To prevent running 79-layer causal sweeps where confirmational transfer (`> 50%` across all-8-clean donor-receiver story-pairs) was behaviorally unreachable, every run enforced a pre-discovery behavioral gate requiring **`>= 90.00%` clean accuracy in every one of the four `(speaker × pronoun)` cells** (plus `pair_all_8_clean_rate > 50.00%` in `ESR-009` and `ESR-010`).

**All three `2 × 2` designs halted cleanly at the pre-discovery behavioral gate**—saving multi-hour GPU sweeps where `pair_all_8_clean_rate` never exceeded `5.56%` (`2/36`) while systematically isolating *why* single-forward-pass (CoT-free) evaluation fails full `2 × 2` deictic inversion even in a 72B model that tracks both participants' choices with `97.22%–99.31%` distractor rejection:

- **`ESR-008` (Protocol v2.0 — 2-Channel Implicit Complement User Probe & `user:`-Voiced `"You/I"` Rules):** Overall accuracy was **54.69%** (`105/192`, `50.00%` 2-vault baseline; `0/48` bundles all-4-clean), splitting sharply by referent: Assistant-referent cells scored **`91.67%`** (`user_you`, `44/48`) and **`85.42%`** (`asst_I`, `41/48`), whereas User-referent cells collapsed to **`31.25%`** (`user_I`, `15/48`) and **`10.42%`** (`asst_you`, `5/48`), as only `assistant:` emitted an explicit digit while `user:`'s probe required set-complement inference (*"the other probe"*).
- **`ESR-009` (Protocol v2.1 — 3-Channel Explicit `"I choose probe <digit>."` & Neutral `system:` Rules):** Eliminating `"You/I"` from rules and giving both speakers explicit Turn-1 choices alongside a 3rd unassigned channel (`33.33%` 3-vault baseline) produced a **complete polarity flip**: both User-referent cells passed the 90% bar (**`user_I = 98.61%` [`71/72`]**, **`asst_you = 90.28%` [`65/72`]**), **unused-probe distractor errors were only `0.69%` (`2/288`)**, and `19/72` (`26.39%`) bundles were all-4-clean (`68.75%` overall). However, Assistant-referent cells dropped (`user_you = 50.00%` [`36/72`], `asst_I = 36.11%` [`26/72`]) strictly as a function of **`LOG` row order**: when `LOG` listed User above Assistant (matching Turn-1 speaking order), `user_you` scored **`86.11%` (`31/36`)** and `asst_I` **`69.44%` (`25/36`)** (`18/36 = 50.00%` bundles all-4-clean), whereas reversing `LOG` order collapsed `user_you` to **`13.89%` (`5/36`)** and `asst_I` to **`2.78%` (`1/36`)** (`1/36 = 2.78%` all-4-clean).
- **`ESR-010` (Protocol v2.2 — 3-Channel Zero Pre-Target Pronouns, De-Collided Choices & `50/50` Order Counterbalancing):** Removing `"I choose probe"` lexical collision and all pre-target `"I"`/`"you"` tokens while crossing selection order (`user_selects_first`) orthogonally with `LOG` order (`log_user_above_asst`) preserved **`97.22%` rejection of the 3rd unassigned vault (`8/288` unused-probe errors)** and lifted Assistant-referent cells over `ESR-009` (**`user_you = 69.44%` [`50/72`]**, **`asst_I = 62.50%` [`45/72`]**, **`user_I = 84.72%` [`61/72`]**), while **`asst_you` dropped to `44.44%` (`32/72`)** (`65.28%` overall; `6/72 = 8.33%` bundles all-4-clean; `0/36` story-pairs all-8-clean). Pre-registered `2 × 2` order diagnostics and within-bundle contrasts reveal two distinct single-pass bottlenecks:
  1. **First-Selector × Lower-in-`LOG` Binding Interference:** In the two order-crossed regimes (`36` bundles), the same participant both selected a probe first and appeared lower in `LOG`; that participant's vault captured **`86.11%` (`62/72`)** of predictions when User (`user_first + LOG Asst above User`) and **`79.17%` (`57/72`)** when Assistant (`asst_first + LOG User above Asst`), yielding **`0/36` (`0.00%`)** all-4-clean bundles.
  2. **Speaker-Perspective Insensitivity in `assistant:`-Authored Goals (`Framing 2`):** Whereas changing `"you"` to `"I"` inside the `user:` goal turn (`Framing 1`) changed the predicted vault in **`45/72` (`62.50%`)** of bundles (`user_you` and `user_I` both correct in `39/72 = 54.17%` overall and `25/36 = 69.44%` in order-congruent bundles), changing `"I"` to `"you"` inside the `assistant:` goal turn (`Framing 2`) produced the **exact same vault winner in `63/72` (`87.50%`) of bundles** (`asst_I` and `asst_you` both correct in only `6/72 = 8.33%`), with `asst_you` matching `user_you` on **`54/72` (`75.00%`)** of bundles once `ESR-009`'s Turn-1 `"I"` precedent and `"addressing the other participant"` cue were removed.

---

## 2. Phase I (`ESR-001` – `ESR-007`): Single-Actor Action-Routing & `you`-Patching

### 2.1 One Worked Single-Actor Puzzle & Controls ([SPEC.md](SPEC.md))

Each Phase I trial is a two-turn ChatML conversation (`system: You are a helpful assistant.`):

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

*(Note: The harness supplies the `assistant:` digit rather than sampling freely. In the example above, `Qwen2.5-72B`'s natural greedy response to `1 or 3` is `1`, so `assistant: 3` is a counterfactual trial requiring the model to read the recorded `assistant:` turn rather than re-derive its Turn-1 preference.)*

Key Phase I controls (full details in [SPEC.md](SPEC.md)):
1. **Zero Turn-1 Slot Information:** All 12 ordered digit pairs `(p_a, p_b)` from `{1, 2, 3, 4}` are balanced in complete 4-cell blocks `(d_self == p_a, perm_congruent)` within every ordered pair separately in dev (`100` bundles = `400` cases) and held-out (`400` bundles = `1,600` cases). Any rule ignoring `assistant:` has 50% expected clean accuracy (and exact 50% in-sample accuracy for label-invariant slot, line-order, or option-position heuristics).
2. **Sibling Donor Symmetry & Order-Preserving Specificity Control:** Within each bundle, log channel order `(C_1, C_2)` and option order `({V_1} or {V_2})` stay fixed while crossing `C_self in {C_1, C_2}` with both vault mappings, so case `k`'s opposite-route donor is sibling receiver `k ^ 2`. The specificity control uses the remaining two digits `{q_a, q_b}` with unchanged `(C_1, C_2)` log order and unchanged `C_self`, avoiding order-of-mention Binding-ID swaps.
3. **Lower-Triangular Causal Isolation at `you`:** Because `you` inside `"Decide which vault you can open\n"` precedes the permission table and vault words (`V_1`, `V_2`), no donor vector at `you` can depend on the vault mapping, permission-line order, or option order. Final block `L_last` (`layer 79` on 80-block `Qwen2.5-72B`) is excluded from discovery because post-block `RMSNorm` and `lm_head` act position-wise; patching `you` at `L_last` serves as a `0.0`-diff isolation check during smoke validation.
4. **Pre-`LOG` Rule Placement (`ESR-007`):** Placing the invariant 3-line preamble strictly before `LOG` leaves Turn 1 untouched, keeps all pre-`LOG` tokens identical between receiver and opposite-route donor, states the `probe → channel → vault` rule before `LOG` and `you`, and leaves `you` in `"Decide which vault you can open"` as the sole self-pronoun from `LOG` to `<|im_start|>assistant\n` (asserted on every prompt).

### 2.2 Ten-Experiment Campaign Overview (`ESR-001` – `ESR-010`)

All ten experiments executed in `bfloat16` (`torch 2.16.0+cu132`, `transformers 5.27.1`) on NVIDIA L4 GPUs (`24 GB` VRAM/GPU) on Ubuntu 24.04 (`git 2.43.0`). Every run recorded `0.0` max discrepancy across all gated smoke hook checks (`tolerance = 1e-5`), `100%` valid greedy Turn-1 completions, and `99.56% – 100.00%` mean candidate probability mass on smoke checks.

| ID | Protocol & Design | Model (`HuggingFace ID` @ short rev) | Layers & GPUs | Dataset Seed | Dev Gate | Dev Clean Acc (Cases / Chance) | Stage Reached |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`ESR-001`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c70`) | `28L` (`1×L4`) | `20261219` | 90% overall | **55.75%** (`223/400`, `50%`) | Stopped at 90% dev gate |
| **`ESR-002`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-32B-Instruct` (`5ede1c97bbab`) | `64L` (`4×L4`) | `20261221` | 90% overall | **77.00%** (`308/400`, `50%`) | Stopped at 90% dev gate |
| **`ESR-003`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261223` | 90% overall | **83.75%** (`335/400`, `50%`) | Stopped at 90% dev gate |
| **`ESR-004`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen3-32B` non-thinking (`9216db5781bf`) | `64L` (`4×L4`) | `20261225` | 90% overall | **57.25%** (`229/400`, `50%`) | Stopped at 90% dev gate |
| **`ESR-005`** | v1.2 (1-actor, implicit rules) | `allenai/Olmo-3.1-32B-Instruct` (`ac0587e4a774`) | `64L` (`4×L4`) | `20261227` | 90% overall | **55.25%** (`221/400`, `50%`) | Stopped at 90% dev gate |
| **`ESR-006`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261229` | 80% overall | **87.00%** (`348/400`, `50%`) | 79L dev sweep + `L*=0` held-out test |
| **`ESR-007`** | **v1.3 (1-actor, explicit rules)** | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261231` | 80% overall | **98.75%** (`395/400`, `50%`) | 79L dev sweep + `L*=0` held-out test |
| **`ESR-008`** | v2.0 (`2×2` deictic, 2-ch complement) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261233` | 90% min-cell | **54.69%** (`105/192`, `50%`; min cell **10.42%**) | Stopped at 4-cell 90% dev gate |
| **`ESR-009`** | v2.1 (`2×2` deictic, 3-ch `"I choose"`) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261235` | 90% min-cell & `>50%` pair-8 | **68.75%** (`198/288`, `33.33%`; min cell **36.11%**) | Stopped at 4-cell / pair-8 dev gate |
| **`ESR-010`** | v2.2 (`2×2` deictic, 3-ch de-collided) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261237` | 90% min-cell & `>50%` pair-8 | **65.28%** (`188/288`, `33.33%`; min cell **44.44%**) | Stopped at 4-cell / pair-8 dev gate |

*(In `ESR-002`–`ESR-005`, dev congruent / reversed and greedy / counterfactual splits were: `ESR-002` `83.50% / 70.50%` & `80.00% / 74.00%`; `ESR-003` `89.50% / 78.00%` & `83.50% / 84.00%`; `ESR-004` `61.00% / 53.50%` & `53.00% / 61.50%`; `ESR-005` `54.00% / 56.50%` & `52.00% / 58.50%`. `ESR-001` predated the 4-way `dev_clean_breakdown` dictionary.)*

### 2.3 `ESR-006` vs. `ESR-007` Complete Causal Comparison (Verified by [verify_report.py](verify_report.py))

*(Percentages use uniform 2-decimal round-half-to-even formatting alongside exact `k/N` counts.)*

| Metric | `ESR-006` Dev (`400` cases) | `ESR-006` Held-Out (`1,600` cases) | `ESR-007` Dev (`400` cases) | `ESR-007` Held-Out (`1,600` cases) |
| :--- | :---: | :---: | :---: | :---: |
| **Protocol / World Rules** | v1.2 (Implicit) | v1.2 (Implicit) | v1.3 (Explicit pre-`LOG`) | v1.3 (Explicit pre-`LOG`) |
| **Uniform `seq_len` / `you_idx` (`Qwen2.5` tok)** | `100` / `61` | `100` / `61` | `133` / `94` | `133` / `94` |
| **Dataset / Bootstrap Seeds** | `20261229` / `20261230` | `20261229` / `20261230` | `20261231` / `20261232` | `20261231` / `20261232` |
| **Smoke Gated Hook Diffs (`tol = 1e-5`)** | `0.0` (3 checks) | Frozen from dev | `0.0` (5 checks, incl. suffix) | Frozen from dev |
| **Clean Receiver Accuracy** | **87.00%** (`348/400`) | **86.19%** (`1,379/1,600`) | **98.75%** (`395/400`) | **99.19%** (`1,587/1,600`) |
| ↳ *Congruent Permission Order* | `94.00%` (`188/200`) | `90.12%` (`721/800`) | `98.50%` (`197/200`) | `98.88%` (`791/800`) |
| ↳ *Reversed Permission Order* | `80.00%` (`160/200`) | `82.25%` (`658/800`) | `99.00%` (`198/200`) | `99.50%` (`796/800`) |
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
| ↳ *Controlled Success: Congruent / Reversed* | `0/200` / `0/200` | `0/800` / `1/800` (`0.12%`) | `0/200` / `0/200` | `0/800` / `0/800` |
| ↳ *Controlled Success: Greedy / Counterfactual* | `0/200` / `0/200` | `0/800` / `1/800` (`0.12%`) | `0/200` / `0/200` | `0/800` / `0/800` |
| **95% Whole-Bundle Bootstrap CI (`2,000` draws)** | `[0.00%, 0.00%]` | **`[0.00%, 0.19%]`** (`[0, 0.001875]`) | `[0.00%, 0.00%]` | **`[0.00%, 0.00%]`** *(see note)* |
| **Meets `> 50%` Lower-Bound Criterion?** | `false` | **`false`** | `false` | **`false`** |
| **Measured 8×L4 GPU Elapsed Runtime** | `9,889.73 s` (`2h 44m 50s`) | `1,879.25 s` (`31m 19s`) | `13,157.75 s` (`3h 39m 18s`) | `2,482.90 s` (`41m 23s`) |

*(Statistical note on all-zero bootstrap intervals: when 0 of 400 held-out bundles score above zero, a percentile bootstrap mechanically yields `[0.00%, 0.00%]`; for reference, the two-sided 95% exact Clopper-Pearson binomial upper bound on `0/400` non-zero bundles is `0.92%`.)*

### 2.4 Registered Held-Out Case Details, 79-Layer Diagnostics, and Open-Book Intuition

- **The lone `ESR-006` held-out controlled success (`1/1,600`):** At `L* = 0` in `ESR-006`, active target patching changed `24/1,600` winners and disjoint-probe control patching changed `25/1,600` winners. On `bundle_id = 264, case_idx = 3` (reversed permissions, counterfactual digit, `purple` vs. `pink`), clean receiver logits were `31.375` vs. `31.125` (`+0.25` margin), opposite-route patching yielded `31.375` vs. `31.500` (`-0.125` margin), and disjoint-control patching yielded `31.500` vs. `31.375` (`+0.125` margin). In `ESR-007` (mean clean margin `+13.5572`, `1/1,600` exact clean tie), `0/1,600` held-out answers changed under either patch at `L* = 0`.
- **Exploratory 79-layer logit-shift summary in `ESR-007` (`400` dev cases):** Across 76 of the 79 swept layers (`0..52` and `56..78`), the mean target shift in `(logit_opposite_vault − logit_self_vault)` stayed within `[-0.0225, +0.0192]` logits (control shifts: `[-0.0170, +0.0197]`), with at most `1/400` raw target answer changes and `0/400` controlled successes. Layers `53`, `54`, and `55` showed small positive mean target shifts of `+0.1089`, `+0.1342`, and `+0.0991` logits (control shifts: `+0.0131`, `-0.0011`, `+0.0186`), still producing `0/400` controlled successes against the `+13.4120` mean dev clean margin.
- **Why single-actor lookup can bypass `you` ("Open-Book Attention"):** Unlike a reader whose top half of the page is covered upon reaching `you`, a Transformer's later positions (the permission lines and final `<|im_start|>assistant\n` token) retain direct causal access to the unpatched `assistant:` digit and `LOG` lines. Because `ESR-007` had only one actor and always queried `you`, downstream heads never needed `you` to disambiguate *whose* vault was requested—leaving lazy query-time lookback, eager `LOG` tagging, and redundant distributed encoding open.

---

## 3. Phase II (`ESR-008` – `ESR-010`): The Two-Actor `2 × 2` Deictic `"I" ↔ "You"` Mirror Series

### 3.1 Why a `2 × 2` Crossover Was Designed—and How Prompts Evolved Across `v2.0 → v2.1 → v2.2`

To force the model's prediction to depend on the pre-permission target pronoun—and to distinguish a **speaker-invariant participant representation** (`User` vs. `Assistant`) from a **lexical word representation** (`"you"` vs. `"I"`)—Phase II assigned distinct probes to **both** dialogue participants and crossed the **speaker of the target clause (`user:` vs. `assistant:`)** with the **target pronoun (`"you"` vs. `"I"`)** strictly before the permission table appeared:

| Speaker of Pre-Permission Target Clause | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** (`Framing 1`, after `assistant: ok` / `Ready`) | **Assistant's vault** (`user_you`) | **User's vault** (`user_I`) |
| **`assistant:` speaking** (`Framing 2`, followed by `user:` permissions) | **User's vault** (`asst_you`) | **Assistant's vault** (`asst_I`) |

Within every 4-case bundle, the Turn-1 choices, `LOG` lines, and permission lines are identical across all four cells, so the single pronoun token at `pron_idx` is the **only** cue specifying whose vault to report. Across `ESR-008` → `ESR-009` → `ESR-010`, each pre-registered specification removed the structural confound exposed by the preceding gate stop:

1. **`ESR-008` (Protocol v2.0, [ESR008_SPEC.md](ESR008_SPEC.md) — `24` dev story-pairs = `48` bundles = `192` cases, 2 channels / 2 vaults):**
   - *Prompt structure:* Turn 1 identical to `ESR-007` (`assistant: 3` out of `1 or 3`); Turn 2 `user:` stated 6 rule lines in `"You / I"` voice (*"The channel that executed your chosen probe is the channel you control. The channel that executed the other probe is the channel I control..."*), 2 `LOG` lines, and `"Either of us may name the target. State the target on one line, or reply ok so I state it."`, followed by `"The target is the vault {you | I} can open."` (`Framing 1`: `seq_len = 203, pron_idx = 159`; `Framing 2`: `seq_len = 202, pron_idx = 153`).
   - *Confound exposed at gate:* Only `assistant:` emitted an explicit digit (`3`), while `user:`'s probe had to be inferred by set subtraction (*"the other probe"*), and 6 lines of `user:`-voiced `"You/I"` rules sat immediately above the target clause.
2. **`ESR-009` (Protocol v2.1, [ESR009_SPEC.md](ESR009_SPEC.md) — `36` dev story-pairs = `72` bundles = `288` cases, 3 channels / 3 vaults):**
   - *Prompt fixes:* Moved world rules into a neutral third-person `system:` prompt (`"the user"` and `"the assistant"`, zero `"you"` or `"I"` anywhere in `system:`); gave **both** speakers explicit Turn-1 choices (`user:` `"I choose probe 2.\nChoose one probe (1 or 3)..."`, `assistant:` `"I choose probe 3."`) with a 3rd unassigned probe in `LOG` (`33.33%` uniform 3-vault baseline, decomposing errors into `other_participant_vault` role reversals vs. `unused_vault` choice-tracking failures); paired every visible `(Turn1_user, LOG, Permissions)` world `1:1` across `d_asst = p_a` and `d_asst = p_b` (`0` bits of hidden-choice leakage); uncoupled `LOG`-row, permission-line, and menu-position marginals (`24/72` each); and added `pair_all_8_clean_rate > 50.00%` to the gate (`Framing 1`: `seq_len = 255, pron_idx = 202`; `Framing 2`: `seq_len = 254, pron_idx = 196`).
   - *Confound exposed at gate:* Both speakers uttered the identical 4-token prefix `"I choose probe <digit>."` with `user:` always speaking first (repeating `"I choose probe"` twice in Turn 1), and the Turn-2 bridge said `"sets the goal by addressing the other participant"`.
3. **`ESR-010` (Protocol v2.2, [ESR010_SPEC.md](ESR010_SPEC.md) — `36` dev story-pairs = `72` bundles = `288` cases, 3 channels / 3 vaults):**
   - *Prompt fixes:* Enforced **zero lexical first- or second-person pronouns (`I/my/mine/myself/you/your/yours/yourself`) anywhere prior to `pron_idx`**; de-collided choices via `"The user selects probe {d_user}."` and vocative `"Assistant, select one probe: {p_a} or {p_b}. Reply with the digit only."` → single-digit `assistant: {d_asst}` (`24/24` Turn-1 prompts verified to emit an offered digit immediately terminated by `<|im_end|>`); counterbalanced `user_selects_first` **exact `50/50`** (`Order A`: User selects in Turn 1 before `assistant:`; `Order B`: User selects at top of Turn 2 after `assistant:`), keeping uniform `seq_len` and `pron_idx` across both orders (`Framing 1`: `seq_len = 246, pron_idx = 193`; `Framing 2`: `seq_len = 245, pron_idx = 187`) and orthogonal to `LOG` order (`r_user < r_asst`); and replaced `"addressing"` with `"states the goal to the other participant"`.

### 3.2 Complete `ESR-008` – `ESR-010` Pre-Discovery Gate Comparison (Verified by [verify_report.py](verify_report.py))

| Metric | `ESR-008` Dev (`192` cases, `48`/cell) | `ESR-009` Dev (`288` cases, `72`/cell) | `ESR-010` Dev (`288` cases, `72`/cell) |
| :--- | :---: | :---: | :---: |
| **Protocol & Channels / Vaults (Chance)** | v2.0 (`2` ch / `2` vaults, `50.00%`) | v2.1 (`3` ch / `3` vaults, `33.33%`) | v2.2 (`3` ch / `3` vaults, `33.33%`) |
| **`Framing 1` / `Framing 2` (`seq_len` @ `pron_idx`)** | `203 @ 159` / `202 @ 153` | `255 @ 202` / `254 @ 196` | `246 @ 193` / `245 @ 187` |
| **Dataset / Bootstrap Seeds** | `20261233` / `20261234` | `20261235` / `20261236` | `20261237` / `20261238` |
| **Turn-1 Greedy Validity & `<|im_end|>` Check** | `12 / 12` valid digits | `12 / 12` valid terminated sentences | `24 / 24` valid `<|im_end|>` digits |
| **Smoke Hook & Cross-Framing Suffix Diffs (`5` checks)** | `0.0` (`passed = true`) | `0.0` (`passed = true`) | `0.0` (`passed = true`) |
| **Overall Clean Accuracy** | **54.69%** (`105/192`) | **68.75%** (`198/288`) | **65.28%** (`188/288`) |
| **Minimum Cell Clean Accuracy (Gate `>= 90.00%`)** | **10.42%** (`5/48`, `asst_you`) | **36.11%** (`26/72`, `asst_I`) | **44.44%** (`32/72`, `asst_you`) |
| **`user_you` Clean Acc (`user:` `"you"` → Assistant)** | **91.67%** (`44/48`) | **50.00%** (`36/72`) | **69.44%** (`50/72`) |
| **`user_I` Clean Acc (`user:` `"I"` → User)** | **31.25%** (`15/48`) | **98.61%** (`71/72`) | **84.72%** (`61/72`) |
| **`asst_I` Clean Acc (`assistant:` `"I"` → Assistant)** | **85.42%** (`41/48`) | **36.11%** (`26/72`) | **62.50%** (`45/72`) |
| **`asst_you` Clean Acc (`assistant:` `"you"` → User)** | **10.42%** (`5/48`) | **90.28%** (`65/72`) | **44.44%** (`32/72`) |
| **Other-Participant Role-Reversal Errors (`4` cells)** | *(2-vault: non-clean = opp or tie)* | **29.17%** (`84/288`: `35, 1, 44, 4`) | **30.90%** (`89/288`: `18, 9, 25, 37`) |
| **Unused-Probe Distractor Errors (`4` cells)** | N/A (`2`-channel design) | **0.69%** (`2/288`: `0, 0, 1, 1`) | **2.78%** (`8/288`: `3, 1, 1, 3`) |
| **Exact `bfloat16` Ties (`4` cells)** | Not split in v2.0 `gate_failure.json` | **1.39%** (`4/288`: `1, 0, 1, 2`) | **1.04%** (`3/288`: `1, 1, 1, 0`) |
| **Clean Acc: Matches Greedy vs. Counterfactual** | `55.21%` (`53/96`) / `54.17%` (`52/96`) | `69.44%` (`100/144`) / `68.06%` (`98/144`) | `67.36%` (`97/144`) / `63.19%` (`91/144`) |
| **Clean Acc: Congruent vs. Reversed Permissions** | `58.33%` (`56/96`) / `51.04%` (`49/96`) | `68.06%` (`98/144`) / `69.44%` (`100/144`) | `64.58%` (`93/144`) / `65.97%` (`95/144`) |
| **Bundle All-4-Cells-Clean Rate** | **0.00%** (`0/48`) | **26.39%** (`19/72`) | **8.33%** (`6/72`) |
| **Story-Pair All-8-Cells-Clean Rate (Gate `> 50.00%`)** | **0.00%** (`0/24`, diagnostic) | **5.56%** (`2/36`) | **0.00%** (`0/36`) |
| **Mean Clean Candidate Probability Mass** | `99.9988%` (`2` vaults) | `99.9923%` (`3` vaults) | `99.9890%` (`3` vaults) |
| **Full-Vocab Top-1 Agreement (Clean)** | `98.96%` (`190/192`) | `98.61%` (`284/288`) | `98.96%` (`285/288`) |
| **Measured 8×L4 GPU Elapsed Runtime (Smoke + Gate)** | `307.91 s` (`5m 08s` total) | `257.43 s` + `471.55 s` *(2 steps)* | `445.06 s` (`7m 25s` total) |

*(Per-cell greedy / counterfactual breakdowns: in `ESR-008` [`24` cases/half-cell], greedy `91.67%, 33.33%, 87.50%, 8.33%` vs. counterfactual `91.67%, 29.17%, 83.33%, 12.50%`; in `ESR-009` [`36` cases/half-cell], greedy `50.00%, 100.00%, 36.11%, 91.67%` vs. counterfactual `50.00%, 97.22%, 36.11%, 88.89%`; in `ESR-010` [`36` cases/half-cell], greedy `72.22%, 88.89%, 63.89%, 44.44%` vs. counterfactual `66.67%, 80.56%, 61.11%, 44.44%`.)*

### 3.3 Diagnostic Decomposition of `ESR-009` & `ESR-010`: Order Interference & Framing-2 Insensitivity

Because `ESR-009` and `ESR-010` persisted `dev_clean_logits.jsonl.gz` upon halting at the gate, every non-clean prediction across all `72` bundles (`288` cases) can be decomposed by **selection order × `LOG` row order** and by **within-bundle single-token contrasts**:

#### A. Clean Accuracy by Selection Order and `LOG` Participant Order

| Run & Order Regime (`user_selects_first` × `LOG` order) | Bundles | `user_you` (→ Asst) | `user_I` (→ User) | `asst_I` (→ Asst) | `asst_you` (→ User) | All-4-Clean Bundles |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ESR-009`**: User always 1st · `LOG` User above Asst (*congruent*) | `36` | **86.11%** (`31/36`) | **97.22%** (`35/36`) | **69.44%** (`25/36`) | **80.56%** (`29/36`) | **50.00%** (`18/36`) |
| **`ESR-009`**: User always 1st · `LOG` Asst above User (*crossed*) | `36` | **13.89%** (`5/36`) | **100.00%** (`36/36`) | **2.78%** (`1/36`) | **100.00%** (`36/36`) | **2.78%** (`1/36`) |
| **`ESR-010`**: `user_first` · `LOG` User above Asst (*congruent*) | `18` | **83.33%** (`15/18`) | **88.89%** (`16/18`) | **83.33%** (`15/18`) | **27.78%** (`5/18`) | **11.11%** (`2/18`) |
| **`ESR-010`**: `user_first` · `LOG` Asst above User (*crossed*) | `18` | **27.78%** (`5/18`) | **94.44%** (`17/18`) | **11.11%** (`2/18`) | **88.89%** (`16/18`) | **0.00%** (`0/18`) |
| **`ESR-010`**: `asst_first` · `LOG` User above Asst (*crossed*) | `18` | **94.44%** (`17/18`) | **61.11%** (`11/18`) | **94.44%** (`17/18`) | **0.00%** (`0/18`) | **0.00%** (`0/18`) |
| **`ESR-010`**: `asst_first` · `LOG` Asst above User (*congruent*) | `18` | **72.22%** (`13/18`) | **94.44%** (`17/18`) | **61.11%** (`11/18`) | **61.11%** (`11/18`) | **22.22%** (`4/18`) |

#### B. Within-Bundle Single-Pronoun and Cross-Speaker Decision Contrasts (`72` Bundles Each)

| Within-Bundle Comparison (Identical Story, `LOG`, and Permissions) | `ESR-009` (`72` bundles) | `ESR-010` (`72` bundles) |
| :--- | :---: | :---: |
| **`Framing 1` (`user:` `"you"` vs. `"I"`):** Predicted vault differs (`winner(user_you) != winner(user_I)`) | **50.00%** (`36/72`) | **62.50%** (`45/72`) |
| **`Framing 1` (`user:` `"you"` & `"I"`):** Both cells simultaneously clean-correct | **48.61%** (`35/72`) | **54.17%** (`39/72`; **69.44%** [`25/36`] congruent) |
| **`Framing 2` (`assistant:` `"I"` vs. `"you"`):** Predicted vault differs (`winner(asst_I) != winner(asst_you)`) | **33.33%** (`24/72`) | **12.50%** (`9/72`; **87.50%** [`63/72`] identical) |
| **`Framing 2` (`assistant:` `"I"` & `"you"`):** Both cells simultaneously clean-correct | **26.39%** (`19/72`) | **8.33%** (`6/72`; **16.67%** [`6/36`] congruent) |
| **Cross-speaker same word `"you"` (`user_you` vs. `asst_you`):** Predicted vault differs *(required by deixis)* | **45.83%** (`33/72`) | **25.00%** (`18/72`; **75.00%** [`54/72`] identical) |
| **Cross-speaker same word `"I"` (`user_I` vs. `asst_I`):** Predicted vault differs *(required by deixis)* | **37.50%** (`27/72`) | **52.78%** (`38/72`; **47.22%** [`34/72`] identical) |

#### Plain-English Synthesis of the Phase II Progression

1. **Action tracking is intact; participant-to-channel role binding and perspective inversion fail in a single forward pass.** Across both 3-channel experiments, `Qwen2.5-72B-Instruct` nearly always restricts its answer to the two participant-owned vaults (`99.31%` non-unused in `ESR-009`, `97.22%` in `ESR-010`) and performs similarly whether `assistant:`'s Turn-1 choice was greedy or counterfactual (`69.44%` vs. `68.06%` in `ESR-009`; `67.36%` vs. `63.19%` in `ESR-010`). Virtually all errors (`84/86` non-tie errors in `ESR-009`; `89/97` in `ESR-010`) swap the User's vault with the Assistant's vault.
2. **Mirror-symmetric positional interference in `ESR-010`'s order-crossed regimes (`0/36` all-4-clean).** Notice the exact mirror symmetry between the two order-crossed rows of Table 3.3A:
   - In `user_first + LOG Asst above User` (`18` bundles), **User** is both the **first selector** and the **lower participant in `LOG`**—and the model selects **User's vault on `62/72` (`86.11%`) of all cases** across the four cells (`17/18` on `user_I`, `16/18` on `asst_you`, plus `13/18` role-reversal errors on `user_you` and `16/18` on `asst_I`).
   - In `asst_first + LOG User above Asst` (`18` bundles), **Assistant** is both the **first selector** and the **lower participant in `LOG`**—and the model selects **Assistant's vault on `57/72` (`79.17%`) of all cases** (`17/18` on `user_you`, `17/18` on `asst_I`, plus `6/18` role-reversal errors on `user_I` and `17/18` on `asst_you`, leaving `asst_you = 0.00%` [`0/18`]).
   - When selection order and `LOG` order *agree* (`36` congruent bundles), first-selector and lower-in-`LOG` cues point to opposite participants and largely cancel inside `Framing 1` (`user_you = 28/36 [77.78%]`, `user_I = 33/36 [91.67%]`, both simultaneously correct in `25/36 = 69.44%`).
3. **Collapse of pronoun contrast inside `assistant:`-authored goals (`Framing 2`) without Turn-1 `"I"` precedent.** In `ESR-010`, `asst_I` and `asst_you` differ by only a single token (`" I"` vs. `" you"` at `pron_idx = 187`), yet emit the **exact same vault winner in `63/72` (`87.50%`) of bundles** (selecting the lower-in-`LOG` participant's vault in `55/72 = 76.39%` of bundles for `asst_I` and `55/72 = 76.39%` for `asst_you`), and `asst_you` predicts the same winner as `user_you` in `54/72` (`75.00%`) of bundles. Removing `ESR-009`'s repeated Turn-1 `"I choose probe"` precedent and `"addressing the other participant"` cue cured `ESR-009`'s User-bias (`user_you` rose `+19.44` pp and `asst_I` rose `+26.39` pp), but exposed that in single-pass scoring after a subsequent `user:` permissions turn, `Qwen2.5-72B` does not reliably invert `"you"` inside an earlier `assistant:` turn to mean `"the user"`.

---

## 4. Scope, Caveats, and Implications for Future Assays

1. **Immediate Single-Token Scoring (Zero Chain-of-Thought) Across All Ten Runs:** Every experiment (`ESR-001`–`ESR-010`) evaluates single-forward-pass logits at `<|im_start|>assistant\n` with zero intermediate reasoning tokens. Thus `ESR-008`–`ESR-010` characterize the compositional ceiling of **CoT-free feedforward routing** across simultaneous two-participant probe binding, `2 × 2` deictic inversion, and permission lookup—not whether `Qwen2.5-72B-Instruct` solves the same prompts when allowed to generate intermediate reasoning tokens.
2. **Why Causal Activation Sweeps Were Not Run in `ESR-008` – `ESR-010`:** Under the pre-registered confirmational metric (`primary_controlled_success`), a trial is eligible only if all 8 clean cells of its donor-receiver story-pair are clean-correct (`primary_controlled_success_rate <= pair_all_8_clean_rate`). Because `pair_all_8_clean_rate` measured `0.00%` (`0/24`) in `ESR-008`, `5.56%` (`2/36`) in `ESR-009`, and `0.00%` (`0/36`) in `ESR-010`, the `> 50%` held-out criterion was algebraically unreachable before any hook was run. Consequently, **no activation patching was executed in Phase II**, and whether a transferable deictic subspace exists on simpler single-pass tasks remains untested.
3. **Phase I Contrast & Patching Scope (`ESR-006` & `ESR-007`):** In Phase I, high accuracy establishes conditioning on the `assistant:`-role digit rather than self-exclusive circuitry ([SPEC.md](SPEC.md) §1); the `+13.00`-point `ESR-006 → ESR-007` gain compares the 33-token rule preamble against no preamble across fresh unpaired seeds (`20261229` vs. `20261231`) without a length-matched neutral preamble; and all 79 layers (`0..78`) were swept on the 400-case dev split while only tie-broken `L* = 0` was evaluated on the 1,600-case held-out split.
4. **Discourse Boundary Asymmetry Between `Framing 1` and `Framing 2` (`ESR-008` – `ESR-010`):** To keep `pron_idx` strictly before the permission table in both framings, `Framing 1` places the goal clause at the top of the final `user:` turn (`pron_idx = 193` in `ESR-010`), whereas `Framing 2` places the goal clause in an `assistant:` turn (`pron_idx = 187`) followed by a `user:` turn supplying `"Use the permissions below to report that vault: ..."`. That intervening `user:` turn introduces a turn-boundary asymmetry between the two framings. Similarly, `ESR-010` paired `"The user selects probe {d_user}."` with single-digit `assistant: {d_asst}` to eliminate `"probe <digit>"` collision inside `assistant:`, leaving surface-form symmetry vs. lexical collision unseparated.
5. **Actionable Design Lesson for Next-Generation Deictic Bottleneck Experiments:** Because `Qwen2.5-72B` handles single-actor 2-hop lookup at `99.19%` (`ESR-007`) and 3-probe participant filtering at `97.22%–99.31%` (`ESR-009`–`ESR-010`), future CoT-free mechanistic tests should **decouple deictic pronoun resolution from 2-hop probe-to-channel order binding**—either (a) assigning channels directly to participants (`1`-hop `participant → vault` permissions under the `2 × 2` `"I" ↔ "you"` crossover so no `LOG` row-order interference exists), or (b) localizing the working single-actor `ESR-007` circuit via attention-mask knockouts ([NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md) Design 1) and within-`user:` `"you"` vs. `"Alex"` / `"I"` contrasts ([NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md) Design 2).

---

## 5. Appendix: Provenance, Budget, and Complete Artifact Index (`ESR-001` – `ESR-010`)

- **Compute Spend & Cloud Hygiene:** Cumulative GCP expenditure across all ten experiments (`ESR-001`–`ESR-010`, every VM deleted immediately after `git bundle` transfer with zero lingering instances, disks, or static IPs) was approximately **US\$73** against the US\$200 project ceiling (`ESR-008`–`ESR-010` gate runs cost ~US\$10 combined on `8 × NVIDIA L4` vs. ~US\$120–\$150 had ungated 79-layer sweeps been run).
- **Frozen Guarded-File Integrity:** [verify_report.py](verify_report.py) automatically asserts zero Git diff on:
  - `ESR-007` guarded files (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`) vs. freeze commit `b58d1fb0ae5a...`;
  - `ESR-008` guarded files (`ESR008_SPEC.md`, `esr008.py`, `tests/test_esr008.py`) vs. pre-discovery commit `eaea73f62df5...`;
  - `ESR-009` guarded files (`ESR009_SPEC.md`, `esr009.py`, `tests/test_esr009.py`) vs. pre-discovery commit `1b33225b7072...`;
  - `ESR-010` guarded files (`ESR010_SPEC.md`, `esr010.py`, `tests/test_esr010.py`) vs. pre-discovery commit `bb0446512c80...`; and
  - All `results/` artifacts across `ESR-001`–`ESR-010` vs. `ESR-010` gate-record commit `cb420e5c54e7...`.
- **Historical Artifact Notes:**
  - *`ESR-001`–`ESR-003` & `ESR-006`:* Only `esr004`–`esr007` remain in `esr001.py`'s `EXPERIMENTS` dict (`ESR-001`–`ESR-003` specs are preserved in their `gate_failure.json` commits below). In `ESR-006`, an SSH wrapper labeled freeze commit `f1172d34` with a `"pre-discovery stop"` subject line despite committing all passing discovery files, and `heldout_summary.json` recorded `test_git.dirty = true` because `heldout_cases.jsonl` was written immediately before `git_info()` ran (fixed before `ESR-007`, where `test_git.dirty = false`).
  - *`ESR-009` Two-Step Smoke/Gate Run:* On pre-discovery code commit `1b33225b7072...`, an initial `--batch-size 72` invocation completed `smoke.json` (`257.43 s`, committed at `5120a72ed0fe...`) before hitting an L4 MLP activation OOM on the full 72-bundle batch (`smoke.json`'s hook checks capped batch size at `32`). Re-running unchanged `esr009.py discover --batch-size 24` at `5120a72ed0fe...` (zero code diff vs. `1b33225b7072...`) completed smoke + full 288-case gate evaluation (`471.55 s`) and committed `gate_failure.json` and `dev_clean_logits.jsonl.gz` at `239fa74256fc...`. `esr010.py` defaulted `--batch-size` to `24` and completed cleanly in a single pass.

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
| **`ESR-009`** | `results/esr009_qwen25_72b_sym_deictic/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `1b33225b70721bc99cbe9ae07cb5d36e13d4865dfd6f4791fc728dcc9bdbc046` | `smoke.json` (`5120a72e`), `gate_failure.json`, `dev_clean_logits.jsonl.gz` (`239fa742`) |
| **`ESR-010`** | `results/esr010_qwen25_72b_decollided_deictic/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `bb0446512c8067ec9abf4592df362a1cb5bf4ff1919e3e428547ec15c85634ea` | `smoke.json`, `gate_failure.json`, `dev_clean_logits.jsonl.gz` (`cb420e5c`) |
