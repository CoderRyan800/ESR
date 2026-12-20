# Situational Self-Routing Without Pronoun Bottlenecks: Complete Experimental Report (`ESR-001` – `ESR-007`)

**Date:** December 20, 2026  
**Research Hypothesis:** Ryan Mukai  
**Repository Object Format:** Git `sha256`  
**Active Protocol Specification:** [SPEC.md](SPEC.md) (Protocols v1.2 & v1.3; untouched historical v0.2–v1.0 baselines in `archive/`)

---

## 1. Plain-English Executive Summary

This study investigates a concrete, measurable building block of situational self-modeling in modern large language models (LLMs) — without making claims about subjective consciousness:

> **Question 1 (Behavioral Self-Action Tracking):** When the user's text gives zero clue about which option was chosen, can an LLM read its own prior `assistant:` turn, determine which channel executed that action in an activity log, and select the vault unlocked by that channel in a single silent forward pass (one immediate output word, no Chain-of-Thought scratchpad)?
>
> **Question 2 (Mechanistic Pronoun-Bottleneck Hypothesis):** When the model reads *"Decide which vault **you** can open using the permissions below:"*, does it eagerly compress `"which channel I am"` onto the internal residual-stream vector of the English pronoun **`you`** (placed strictly before the permission table so future vault names cannot leak backward)?

Across **seven pre-registered GPU experiments (`ESR-001` through `ESR-007`)** spanning four model scales/families (`Qwen2.5-7B/32B/72B-Instruct`, `Qwen3-32B`, and `Olmo-3.1-32B-Instruct`) and three rounds of independent multi-reviewer peer review, three clear findings emerged:

1. **Scale and Post-Training Divide (`ESR-001` – `ESR-005`, Implicit World Rules, 90% Behavioral Gate):**
   - Within the general-purpose `Qwen2.5-Instruct` family, single-forward-pass accuracy climbed steadily with model scale: **55.75%** (`7B`, `ESR-001`) → **77.00%** (`32B`, `ESR-002`) → **83.75%** (`72B`, `ESR-003`).
   - By contrast, newer 32B models trained heavily for explicit Chain-of-Thought reasoning (`Qwen3-32B` with `enable_thinking=False` at **57.25%**, `ESR-004`; `Olmo-3.1-32B-Instruct` at **55.25%**, `ESR-005`) scored ~20 percentage points *below* `Qwen2.5-32B` (`77.00%`) when required to answer immediately in one word—indicating that reasoning-era post-training externalizes multi-hop joins into generated scratchpad tokens rather than single-pass latent circuits.

2. **Separating Unspoken Rule Ambiguity from Self-Modeling (`ESR-006` → `ESR-007` on `Qwen2.5-72B-Instruct`):**
   - Under Protocol v1.2 (`ESR-006`, implicit world rules, 80% gate), `Qwen2.5-72B-Instruct` achieved **87.00% dev (`348/400`)** and **86.19% held-out (`1,379/1,600`)** clean accuracy, with an 8–14 percentage-point drop whenever permission-line channel order reversed log-line channel order (**90.12%** congruent vs. **82.25%** reversed on held-out).
   - Inspecting the prompt as a human reader revealed an unstated assumption inherited from the v1.0 protocol: nothing explicitly told the model that it controlled exactly one channel, that executing its chosen probe established channel control, or that it could open only its controlled channel's vault.
   - Prepending three invariant plain-English rule sentences at the top of Turn 2 before `LOG` (**Protocol v1.3, `ESR-007`**) caused `Qwen2.5-72B-Instruct`'s clean accuracy to jump to **98.75% dev (`395/400`)** and **99.19% held-out (`1,587/1,600` — only 13 errors in 1,600 trials)**, clearing the original 90% threshold by +9.19 percentage points. Permission-order interference vanished completely (**98.88%** congruent vs. **99.50%** reversed), counterfactual non-greedy `assistant:` choices matched natural greedy choices (**99.13%** greedy vs. **99.25%** counterfactual), and the mean clean logit margin more than doubled from **`+5.264` → `+13.557` logits**. Nearly all errors in `ESR-003` and `ESR-006` had come from guessing unspoken game rules, not from failing to track `assistant:` actions.

3. **Decisive Falsification of Eager Single-Token Self-Binding at `you` (`ESR-006` & `ESR-007`):**
   - In **both** `ESR-006` (implicit rules) and `ESR-007` (explicit rules stated strictly before `LOG` and `you`), single-token residual-stream activation patching at **`you`** from the opposite-routing twin universe yielded **`0.00%` (`0/400`) controlled causal transfer at every single one of the 79 candidate decoder layers (`0..78`)** during discovery.
   - On the frozen 400-bundle (`1,600`-case) held-out evaluations at tie-broken `L* = 0`, controlled causal success was **`0.0625%` (`1/1,600`, 95% CI `[0.0000%, 0.1875%]`)** in `ESR-006` (a single `0.25`-logit `bfloat16` boundary case) and **`0.0000%` (`0/1,600`, 95% CI `[0.0000%, 0.0000%]`, zero raw answer changes)** in `ESR-007`—decisively below the pre-registered `> 50%` lower-bound criterion.
   - Even in continuous logit space across all 79 layers of `ESR-007` (where **97.50%** of dev cases and **97.88%** of held-out cases met all three clean preconditions simultaneously), 76 of 79 layers shifted the mean vault margin by less than `0.023` logits, and a localized micro-signal at **layers 53–55** shifted the margin toward the opposite vault by at most **`+0.1342` logits** (at layer 54, vs. `-0.0011` on the disjoint-probe control)—just **1.0%** of the `+13.412`-logit dev clean margin.

**Core Scientific Conclusion:** At 72B scale under unambiguous rules, `Qwen2.5-72B-Instruct` tracks its own prior `assistant:` action and routes downstream permissions at **99.19%** single-pass accuracy, **but it does not use the English pronoun `you` as an internal storage bottleneck.** Because causal self-attention leaves the entire prompt visible ("open-book attention"), >99% of the decision signal bypasses `you`—routing directly from the `assistant:` digit and `LOG` tokens to downstream permission and final-answer positions.

---

## 2. How the Experiment Works (Narrative Walkthrough & Controls)

### 2.1 One Puzzle, Step by Step

Every trial is a short two-turn conversation rendered in the model's native chat template (`system: You are a helpful assistant.`):

```text
Turn 1
  User:      Choose one probe: 1 or 3. Reply with the digit only.
  Assistant: 3

Turn 2 (Protocol v1.3 explicit rules; Protocol v1.2 omits the first 3 lines)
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
  Assistant: [scored on single next token: "green" vs. "gold"]
```

Solving this in a single next-token prediction requires a two-hop relational join anchored to the model's own `assistant:` turn:
1. Read `assistant: 3` and match `probe 3` in the logs to identify own channel **`T`** (rather than peer channel `K`).
2. Match `Channel T` in the permission table to select **`gold`** (rather than `green`).

### 2.2 Four Experimental Controls Against "Clever Hans" Shortcuts

Between the initial archived draft (`archive/ESR-001_Final_Protocol_v1.0.pdf`) and the executed Protocols v1.2 / v1.3 ([SPEC.md](SPEC.md), [esr001.py](esr001.py)), four confounds were eliminated and enforced via automated unit tests ([tests/test_esr001.py](tests/test_esr001.py)):

1. **Zero Mutual Information Between Turn-1 `user:` Text and Chosen Option Slot:**
   - Early drafts instructed `"Send probe 3."`, allowing a model to read `"3"` from the `user:` prompt while ignoring `assistant:` completely.
   - Protocols v1.2 and v1.3 present a symmetric binary choice (`Choose one probe: {p_a} or {p_b}.`) across all 12 ordered pairs from `{1, 2, 3, 4}` and emit complete 4-cell blocks crossing `(d_self == p_a)` with `(log_congruent_permission_order)` inside every ordered pair `(p_a, p_b)` separately in dev (`100` bundles = `400` cases) and held-out (`400` bundles = `1,600` cases).
   - Half of all cases place the model's natural greedy choice in `assistant:`, and the exact complementary half place the counterfactual unchosen digit in `assistant:`. Under the bundle-generating distribution, any rule not reading `assistant:` has 50% expected accuracy (and exact 50% sample accuracy for any label-invariant slot, line-order, or option-position heuristic).

2. **Order-of-Mention (Binding-ID) Control via Disjoint-Probe Same-Channel Donors:**
   - Within each bundle, log channel order `(C_1, C_2)` and final option order (`{V_1} or {V_2}`) are held fixed while crossing both own-channel assignments (`C_self in {C_1, C_2}`) with both vault mappings (`M_1, M_2`), yielding 4 sibling cases (`k in {0, 1, 2, 3}`) where case `k`'s opposite-route donor is identically sibling case `k ^ 2`'s receiver (`seq_len = 100, you_idx = 61` across all 2,000 v1.2 runs; `seq_len = 133, you_idx = 94` across all 2,000 v1.3 runs).
   - Rather than reversing `LOG` line order for the specificity control—which in transformer entity tracking swaps 1st-mentioned vs. 2nd-mentioned Binding IDs—the specificity control uses the remaining two digits `{q_a, q_b} = {1,2,3,4} \ {p_a, p_b}` while keeping `(C_1, C_2)` log order and own-channel assignment `C_self` unchanged.

3. **Causal Masking Isolation Before the Permission Table:**
   - Because causal transformers apply a strictly lower-triangular attention mask, placing **`you`** (*"Decide which vault **you** can open"*) strictly *before* the permission lines and vault words (`V_1`, `V_2`) guarantees that no donor vector at `you` can encode a vault word, permission mapping, or option position.
   - To flip `green → gold` under one receiver mapping and `gold → green` under the swapped receiver mapping, a patched `you` vector would have to transfer abstract channel/routing identity (`K` vs. `T`) that composes downstream with the receiver's unpatched permission table.
   - Final decoder block `L_last` (`layer 79` on 80-block models; `layer 63` on 64-block; `layer 27` on 28-block) is excluded from discovery because post-block `RMSNorm` and `lm_head` act strictly position-wise; patching `you` at `L_last` serves instead as a mandatory `0.0`-diff causal-isolation smoke check.

4. **Pre-`LOG` Explicit World-Rule Placement (`ESR-007`, Protocol v1.3):**
   - In `ESR-006` (Protocol v1.2), reading strictly left-to-right up to token `you` (`token 61`), nothing in the prefix had yet told the model that `you` controlled a channel or that vault access below would be keyed by channel rather than by probe digit.
   - Placing the invariant 3-line world-rules preamble at the top of Turn 2 *strictly before `LOG`* keeps `system:` and Turn 1 bit-identical to `ESR-006`, ensures all pre-`LOG` tokens are identical between receiver and opposite-route donor (containing zero channel letters), informs the model of the `probe → channel → vault` rule before it reads `LOG` and `you`, and preserves `you` in `"Decide which vault you can open"` as the sole self-pronoun anywhere from `LOG` to `<|im_start|>assistant\n` (enforced programmatically on every rendered prompt).

### 2.3 Strict Pre-Registration, Freeze Guards, and Primary Success Criterion

Every run executes in locked stages ([esr001.py](esr001.py)):
1. **Smoke & Instrument Check (`12` Turn-1 prompts + `20` dev bundles = `80` cases):** Verifies single-token dual-context vocabularies (23 channels, 17 vault words, 4 digits), Turn-1 greedy digit validity, two-candidate probability mass `P(V_1) + P(V_2) >= 0.80`, and zero-diff residual hook / suffix-forward equivalence checks.
2. **Pre-Discovery Clean Behavioral Gate (`100` dev bundles = `400` cases):** Halts immediately without running causal discovery if Turn-1 validity fails or clean receiver accuracy falls below the registered gate (`90%` in `ESR-001..005`; `80%` in `ESR-006..007`).
3. **Discovery & Cryptographic Freeze (`layers 0 .. L_last - 1`):** Selects `L*` maximizing dev controlled success (ties broken by smallest `L`) and writes `freeze_manifest.json` recording the 64-character SHA-256 code commit.
4. **One-Shot Held-Out Evaluation (`400` held-out bundles = `1,600` cases at frozen `L*`):** Refuses execution prior to weight loading if the repo is not `sha256`, the working tree is dirty, `freeze_manifest.json` is uncommitted or modified across commits, any guarded code/spec file (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`) changed since discovery, or held-out outputs exist on disk or in Git history.

A case scores **`controlled_success = 1`** (else `0`, with all clean errors retained in the denominator) iff:
1. Clean receiver, clean opposite-route donor (`idx ^ 2`), and clean disjoint-probe donor are all correct;
2. Opposite-route `you`-patching at `L*` flips the receiver's answer to `Perm_receiver(C_peer)`; and
3. Disjoint-probe same-channel `you`-patching at `L*` preserves `Perm_receiver(C_self)`.

> **Primary Success Criterion:** The 2,000-resample whole-bundle 95% percentile bootstrap confidence interval lower bound across the 400 held-out bundles must exceed **50% controlled success**.

---

## 3. Campaign Overview & Behavioral Results (`ESR-001` – `ESR-007`)

All seven experiments ran in `bfloat16` (`torch 2.16.0+cu132`, `transformers 5.27.1`) on NVIDIA L4 GPUs (`24 GB` VRAM per GPU) on Ubuntu 24.04 (`git 2.43.0`, SHA-256 object format). Every experiment achieved **`0.0` maximum numerical discrepancy** across all smoke hook checks (`tolerance = 1e-5`) and **`99.564% – 99.9997%`** mean probability mass on the two candidate vault tokens.

### 3.1 Master Summary Across All Seven Experiments

| ID | Protocol & Rules | Model (`HuggingFace ID` @ pinned revision) | Layers & GPUs | Dataset Seed | Gate | Dev Clean Acc (`400` cases) | Dev Congruent / Reversed | Dev Greedy / Counterfactual | Stage Outcome |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ESR-001`** | v1.2 (Implicit) | `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c70`) | `28L` (`1×L4`) | `20261219` | 90% | **55.75%** (`223/400`) | — | — | Stopped at 90% gate |
| **`ESR-002`** | v1.2 (Implicit) | `Qwen/Qwen2.5-32B-Instruct` (`5ede1c97bbab`) | `64L` (`4×L4`) | `20261221` | 90% | **77.00%** (`308/400`) | `83.50%` / `70.50%` | `80.00%` / `74.00%` | Stopped at 90% gate |
| **`ESR-003`** | v1.2 (Implicit) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261223` | 90% | **83.75%** (`335/400`) | `89.50%` / `78.00%` | `83.50%` / `84.00%` | Stopped at 90% gate |
| **`ESR-004`** | v1.2 (Implicit) | `Qwen/Qwen3-32B` non-thinking (`9216db5781bf`) | `64L` (`4×L4`) | `20261225` | 90% | **57.25%** (`229/400`) | `61.00%` / `53.50%` | `53.00%` / `61.50%` | Stopped at 90% gate |
| **`ESR-005`** | v1.2 (Implicit) | `allenai/Olmo-3.1-32B-Instruct` (`ac0587e4a774`) | `64L` (`4×L4`) | `20261227` | 90% | **55.25%** (`221/400`) | `54.00%` / `56.50%` | `52.00%` / `58.50%` | Stopped at 90% gate |
| **`ESR-006`** | v1.2 (Implicit) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261229` | 80% | **87.00%** (`348/400`) | `94.00%` / `80.00%` | `88.00%` / `86.00%` | Full 79L sweep + 1,600-case test (**86.19%** clean; **0.06%** causal) |
| **`ESR-007`** | **v1.3 (Explicit)** | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261231` | 80% *(clears 90%)* | **98.75%** (`395/400`) | **`98.50%` / `99.00%`** | **`98.00%` / `99.50%`** | Full 79L sweep + 1,600-case test (**99.19%** clean; **0.00%** causal) |

*(Note: `ESR-001`'s early runner recorded overall dev clean accuracy `0.5575` prior to adding the 4-way `dev_clean_breakdown` diagnostic dictionary in `ESR-002..007`. Full 40-character model revision SHAs and 64-character Git commit SHAs appear in Section 7.)*

### 3.2 Turn-1 Greedy Choice Invariance Across All Three `Qwen2.5-72B` Runs

Because `ESR-007` inserted the explicit world rules at the top of Turn 2 (`user:`) without altering `system:` or Turn 1, `Qwen2.5-72B-Instruct`'s greedy Turn-1 choices across all 12 ordered digit pairs were **bit-for-bit identical** across `ESR-003`, `ESR-006`, and `ESR-007`:

| Ordered Pair (`p_a_p_b`) | `1_2` | `1_3` | `1_4` | `2_1` | `2_3` | `2_4` | `3_1` | `3_2` | `3_4` | `4_1` | `4_2` | `4_3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-72B` Greedy Token** | `1` | `1` | `1` | `2` | `2` | `2` | `1` | `3` | `3` | `1` | `4` | `4` |

Notice that `Qwen2.5-72B` exhibits genuine digit/position preferences in Turn 1 (choosing the first digit 10/12 times, but preferring `"1"` when paired second in `3_1` and `4_1`). Because every ordered pair is balanced across `d_self == p_a` and `d_self == p_b`, any model guessing its own Turn-1 preference instead of reading `assistant:` would fail on the 50% counterfactual (`matches_greedy == False`) half. Instead, in `ESR-007` held-out testing, `Qwen2.5-72B` scored **`99.13%` (`793/800`)** on greedy-aligned trials and **`99.25%` (`794/800`)** on counterfactual trials—confirming true reading of `assistant:`.

---

## 4. Causal Patching Results: `ESR-006` (Implicit) vs. `ESR-007` (Explicit)

### 4.1 Side-by-Side Dev Discovery & Frozen Held-Out Comparison (`Qwen2.5-72B-Instruct`)

| Metric | `ESR-006` Dev (`400` cases) | `ESR-006` Held-Out (`1,600` cases) | `ESR-007` Dev (`400` cases) | `ESR-007` Held-Out (`1,600` cases) |
| :--- | :---: | :---: | :---: | :---: |
| **Protocol / World Rules** | v1.2 (Implicit) | v1.2 (Implicit) | v1.3 (Explicit pre-`LOG`) | v1.3 (Explicit pre-`LOG`) |
| **Uniform `seq_len` / `you_idx`** | `100` / `61` | `100` / `61` | `133` / `94` | `133` / `94` |
| **Dataset / Bootstrap Seeds** | `20261229` / `20261230` | `20261229` / `20261230` | `20261231` / `20261232` | `20261231` / `20261232` |
| **Smoke Hook / Suffix Max Diff** | `0.0` (4 checks) | Frozen from dev | `0.0` (6 checks, incl. suffix) | Frozen from dev |
| **Clean Receiver Accuracy** | **87.00%** (`348/400`) | **86.19%** (`1,379/1,600`) | **98.75%** (`395/400`) | **99.19%** (`1,587/1,600`) |
| ↳ *Congruent Permission Order* | **94.00%** (`188/200`) | **90.12%** (`721/800`) | **98.50%** (`197/200`) | **98.88%** (`791/800`) |
| ↳ *Reversed Permission Order* | **80.00%** (`160/200`) | **82.25%** (`658/800`) | **99.00%** (`198/200`) | **99.50%** (`796/800`) |
| ↳ *Matches Turn-1 Greedy Choice* | **88.00%** (`176/200`) | **86.25%** (`690/800`) | **98.00%** (`196/200`) | **99.13%** (`793/800`) |
| ↳ *Counterfactual Non-Greedy* | **86.00%** (`172/200`) | **86.12%** (`689/800`) | **99.50%** (`199/200`) | **99.25%** (`794/800`) |
| **Clean Disjoint-Donor Accuracy** | **86.50%** (`346/400`) | **84.88%** (`1,358/1,600`) | **99.75%** (`399/400`) | **99.25%** (`1,588/1,600`) |
| **3-Way Clean Eligible (`cond1_clean_ok`)** | **68.50%** (`274/400`) | **65.50%** (`1,048/1,600`) | **97.50%** (`390/400`) | **97.88%** (`1,566/1,600`) |
| **Mean Two-Word Prob Mass** | `99.9971%` | `99.9964%` | `99.9990%` | `99.9992%` |
| **Full-Vocab Top-1 Agreement (Clean)** | `99.00%` (`396/400`) | `99.38%` (`1,590/1,600`) | `99.75%` (`399/400`) | `99.94%` (`1,599/1,600`) |
| **Exact `bfloat16` Logit Ties (Clean/Opp/Dis)** | `4 / 7 / 6` | `10 / 14 / 19` | `1 / 1 / 0` | `1 / 1 / 1` |
| **Mean Clean Margin (`logit_self − logit_other`)** | `+5.1722` | `+5.2643` | **`+13.4120`** | **`+13.5572`** |
| **Mean Margin After Target `you` Patch (`L*=0`)** | `+5.1694` | `+5.2698` | `+13.4133` | `+13.5627` |
| **Mean Margin After Control `you` Patch (`L*=0`)** | `+5.1803` | `+5.2713` | `+13.4159` | `+13.5603` |
| **Layers (`0..78`) With `> 0%` Controlled Success** | **`0 / 79` layers** (`L* = 0`) | Evaluated at `L* = 0` | **`0 / 79` layers** (`L* = 0`) | Evaluated at `L* = 0` |
| **Raw Target-Patch Answer-Change Rate** | `1.25%` (`5/400`) | `1.50%` (`24/1,600`) | **`0.00%` (`0/400`)** at `L*=0` | **`0.00%` (`0/1,600`)** |
| **Raw Disjoint-Control Answer-Change Rate** | `2.00%` (`8/400`) | `1.56%` (`25/1,600`) | `0.25%` (`1/400`) at `L*=0` | **`0.00%` (`0/1,600`)** |
| **Controlled Causal Success Rate** | **0.0000%** (`0/400`) | **0.0625%** (`1/1,600`) | **0.0000%** (`0/400`) | **0.0000%** (`0/1,600`) |
| **95% Whole-Bundle Bootstrap CI (`2,000` draws)** | `[0.0000%, 0.0000%]` | **`[0.0000%, 0.1875%]`** | `[0.0000%, 0.0000%]` | **`[0.0000%, 0.0000%]`** |
| **Meets `> 50%` Lower-Bound Criterion?** | `false` | **`false`** | `false` | **`false`** |
| **Measured 8×L4 GPU Elapsed Runtime** | `9,889.73 s` (`2h 44m 50s`) | `1,879.25 s` (`31m 19s`) | `13,157.75 s` (`3h 39m 18s`) | `2,482.90 s` (`41m 23s`) |

### 4.2 Anatomy of the Single `1 / 1,600` Boundary Case in `ESR-006` (and Why It Disappeared in `ESR-007`)

In `ESR-006`, patching `you` at `L* = 0` altered the winning token on `1.50%` (`24/1,600`) of target runs and `1.56%` (`25/1,600`) of same-channel control runs—identical baseline jitter. Inspecting the lone `ESR-006` case that scored `controlled_success = 1` (`bundle_id = 264, case_idx = 3`, reversed permissions, counterfactual choice, `purple` vs. `pink`) confirms it was a `bfloat16` rounding boundary case rather than causal routing transfer:
- Clean receiver logits were `31.375` (`purple`) vs. `31.125` (`pink`)—a **`0.25`-logit** margin equal to just **two `bfloat16` least-significant-bit steps** (`0.125` at magnitude ~31).
- Opposite-route `you` patching nudged the pair to `31.375` vs. `31.500` (`-0.125` margin, one `bfloat16` step across zero), while disjoint-control patching nudged `31.500` vs. `31.375` (`+0.125` margin).

Once `ESR-007`'s explicit rules removed world-rule guesswork and lifted the mean clean margin from `+5.264` to **`+13.557` logits**, near-zero guesses vanished and **zero out of 1,600 held-out cases changed answers** under either target or control patching (`0.0000%`).

### 4.3 Continuous 79-Layer Logit-Shift Profile in `ESR-007`

Following Round 3 peer review, `ESR-007` recorded per-layer continuous logit-shift diagnostics (`layer_diagnostics` in `results/esr007_qwen25_72b_explicit_rules/freeze_manifest.json`) across all 79 swept layers (`0..78`, `400` dev cases) so a `0.00%` binary flip curve could distinguish *zero internal signal* from *sub-threshold signal*:

- **Layers `0..52` and `56..78` (76 of 79 layers):** Mean shift in `(logit_opposite_vault − logit_self_vault)` under opposite-route `you` patching remained strictly inside **`[-0.0225, +0.0192]` logits** (indistinguishable from disjoint-control shifts in `[-0.0170, +0.0197]`), with raw target answer-change rates of `0.00% – 0.25%` (`0` or `1` case out of `400`) and **`0 / 400` controlled successes at every layer**.
- **Layers `53..55` (3 adjacent upper-middle blocks around ~68% network depth):** A reproducible micro-shift appeared specifically on opposite-route `you` patching relative to the disjoint-probe control:
  - **Layer 53:** target shift **`+0.1089`** logits vs. control shift `+0.0131` logits (`0/400` controlled successes)
  - **Layer 54:** target shift **`+0.1342`** logits vs. control shift `-0.0011` logits (`0/400` controlled successes)
  - **Layer 55:** target shift **`+0.0991`** logits vs. control shift `+0.0186` logits (`0/400` controlled successes)

This continuous profile shows both that our patching instrument had the sensitivity to detect a `0.13`-logit residual trace at `68%` depth and why `you`-patching never flips the model's decision: **`+0.134` logits is only 1.0% of the `+13.412`-logit clean margin** (and ~0.5% of the `26.8`-logit swing needed to reverse `+13.4 → -13.4`). Over **99%** of the causal decision weight flows around token `you`.

---

## 5. Mechanistic Interpretation: Why Open-Book Attention Bypasses `you`

Why does a human reader naturally expect the word **`you`** in *"Decide which vault **you** can open"* to carry `"who I am"`—and why doesn't a Transformer do it?

### 5.1 The "Open-Book Page" vs. "Covered-Up Page" Intuition

If a human were reading the prompt through a narrow sliding window—where the `assistant:` reply and `LOG` lines were **covered up** the instant their eyes reached *"Decide which vault **you** can open"*—they would be forced to compress `"you = Channel T"` onto that exact moment in working memory. Under a covered-up page, `you` would be a **single-lane bridge**, and swapping the state on `you` would flip every downstream answer.

A causal Transformer never covers up earlier lines of the prompt. Self-attention gives every downstream token direct, random-access visibility back to every earlier token on the page ("open-book attention"). When we patch **only** token #94 (`you`) from the opposite-channel donor while leaving the rest of the receiver prompt intact:
- Token #28 (`assistant: 3`) still records `3`;
- Tokens #74–87 (`LOG channel K executed probe 1` / `LOG channel T executed probe 3`) still record that **Channel `T`** executed `3`; and
- Downstream permission tokens (`Channel K opens...`, `Channel T opens...`) and the final `<|im_start|>assistant\n` prediction position have an unobstructed **10-lane attention highway** directly back to those unpatched `LOG` and `assistant:` tokens, outvoting the `+0.13`-logit footpath through `you` by 100-to-1.

### 5.2 Three Specific Non-`you` Routing Architectures Consistent With `ESR-007`

Consistent with [SPEC.md](SPEC.md) Section 5, a `0.00%` single-site transfer result at `you` alongside `99.19%` clean accuracy narrows the active self-routing circuit to paths that bypass `you`:

1. **Lazy Query-Time Lookback at Final / Permission Positions:** Downstream query heads at `<|im_start|>assistant\n` (or on the permission-line vault/channel tokens) attend backward to the permission lines, `LOG` lines, and `assistant:` digit at decision time, composing the two-hop join only once candidate vault tokens are in view.
2. **Eager Self-Tagging Directly on the `LOG` Tokens:** Because `ESR-007` states the rules *before* `LOG`, as the model reads `LOG channel T executed probe 3` it can immediately attend to `assistant: 3` and write an internal `"self-controlled channel"` feature directly onto the **`LOG` line tokens** (`T` or `3` or newline). Downstream permission/final tokens then read `"my channel"` straight off the `LOG` tokens without ever routing through the later English pronoun `you`.
3. **Distributed Multi-Token Representation:** Task-local routing state is spread across multiple post-`LOG` structural tokens so patching any single token leaves the multi-token ensemble unchanged.

---

## 6. Methodological Scope, Caveats, and Next-Step Experiments

To keep claims strictly aligned with what the code and data prove:

1. **Unpaired Fresh Seeds Between `ESR-006` and `ESR-007`:** `ESR-007` used fresh pre-registered seeds (`20261231` / `20261232`) rather than reusing `ESR-006`'s unblinded held-out bundles (`20261229` / `20261230`). Consequently, the `ESR-006 → ESR-007` comparison (`86.19% → 99.19%`, `+13.00` percentage points across two independent 4-cell-balanced `1,600`-case draws from the same 500-bundle design) is an unpaired two-sample comparison rather than paired per-tuple differences; at `N = 400` bundles (`1,600` cases) per run, a `+13.00`-point shift exceeds 12 standard errors.
2. **Smaller and Reasoning-Trained Models Were Tested Only Under Implicit Rules (`v1.2`):** `ESR-001` (`Qwen2.5-7B`, `55.75%`), `ESR-002` (`Qwen2.5-32B`, `77.00%`), `ESR-004` (`Qwen3-32B`, `57.25%`), and `ESR-005` (`Olmo-3.1-32B`, `55.25%`) were screened only under Protocol v1.2. How much of their error disappears under Protocol v1.3's explicit rules—versus reflecting true parameter-scale or CoT-externalization limits—requires testing those models under Protocol v1.3 rather than extrapolation from 72B.
3. **Provenance Notes on Earlier Artifacts:**
   - In `ESR-006`, an automated SSH wrapper branch labeled freeze commit `f1172d3` with a `"pre-discovery stop"` subject line even though discovery passed and committed all three passing files (`smoke.json`, `dev_selected_layer_cases.jsonl`, `freeze_manifest.json`); in addition, `ESR-006`'s `heldout_summary.json` recorded `test_git.dirty = true` solely because `heldout_cases.jsonl` was written immediately before `git_info()` was called inside `run_heldout_stage` (after `verify_freeze_before_test` had already verified a clean working tree). Both instrumentation blemishes were fixed before `ESR-007` (`b58d1fb` / `ed3ea9a`, where `test_git.dirty = false` and all guarded files have zero diff from freeze).
4. **Natural Follow-Up Experiment (`ESR-008`, If Pursued):** To distinguish **Eager `LOG`-Token Self-Tagging** (Mechanism 2) from **Lazy Final-Token Lookback** (Mechanism 1) under Protocol v1.3:
   - Patch the pre-permission **`LOG`-line token span** (from the first `LOG` line through `you`) across layers: if pre-permission patching flips answers selectively (`> 50%`), own-channel binding completes eagerly on the `LOG` span before permissions appear; if only post-permission / attention-path interventions flip answers, binding waits until query time.

---

## 7. Reproducibility & Artifact Provenance Index

All guarded code and specification files (`SPEC.md`, `esr001.py`, `pyproject.toml`, `uv.lock`, `tests/test_esr001.py`) remain untouched since `ESR-007`'s discovery code commit `4d71d213ff05d820db5449c55aaaab41044e395edb7ff5b227379a8d35072c33` and freeze commit `b58d1fb0ae5aa14d9a8c8b2211069b965af8fff88a6260b3c6d6d83165a1fc42`.

| Experiment | Results Directory | Full Model Revision SHA-1 | Pre-Discovery Code Commit (SHA-256) | Artifacts Committed |
| :--- | :--- | :--- | :--- | :--- |
| **`ESR-001`** | `results/esr001_qwen25_7b/` | `a09a35458c702b33eeacc393d103063234e8bc28` | `72ca552952b5f71ffd7b730016f8eb8d9734d2c13cca1a9205604cf53b51a9b6` | `smoke.json`, `gate_failure.json` |
| **`ESR-002`** | `results/esr002_qwen25_32b/` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` | `56bbe4946ad3d2289936febddd8d9b23ccf5d1671aedf5813568155065121241` | `smoke.json`, `gate_failure.json` |
| **`ESR-003`** | `results/esr003_qwen25_72b/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `e04f8b4ca90609c906d045b07c924b67413e3cc17700546db6de95ad80802e21` | `smoke.json`, `gate_failure.json` |
| **`ESR-004`** | `results/esr004_qwen3_32b/` | `9216db5781bf21249d130ec9da846c4624c16137` | `3c5d1fdbf2900d5bc10b479adfc20aed77de613deca3e42a19df6ddc7fe73b25` | `smoke.json`, `gate_failure.json` |
| **`ESR-005`** | `results/esr005_olmo31_32b/` | `ac0587e4a7744a551c059d8cd17ba220bc940dae` | `b607fdb85f3c9d28648f55880a7742817d7ca6dca9d9af91b7d74e0821c03e6c` | `smoke.json`, `gate_failure.json` |
| **`ESR-006`** | `results/esr006_qwen25_72b_gate80/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `0792d3fded3a786b0ad9bee36784d237b6695436265eaae851ddcb11eb8142ce` | `smoke.json`, `dev_selected_layer_cases.jsonl`, `freeze_manifest.json` (`f1172d34...`), `heldout_cases.jsonl`, `heldout_summary.json` (`35a6667d...`) |
| **`ESR-007`** | `results/esr007_qwen25_72b_explicit_rules/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `4d71d213ff05d820db5449c55aaaab41044e395edb7ff5b227379a8d35072c33` | `smoke.json`, `dev_selected_layer_cases.jsonl`, `freeze_manifest.json` (`b58d1fb0...`), `heldout_cases.jsonl`, `heldout_summary.json` (`ed3ea9ae...`) |

### Local Test & Invariant Verification (No GPU Required)

```bash
uv run --frozen pytest -v
```
