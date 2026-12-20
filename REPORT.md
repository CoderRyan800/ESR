# Situational Action-Routing Without a Pronoun Bottleneck: Experimental Report (`ESR-001` – `ESR-007`)

**Date:** December 20, 2026  
**Research Hypothesis:** Ryan Mukai  
**Repository Object Format:** Git `sha256`  
**Frozen Protocol Specification:** [SPEC.md](SPEC.md) · **Data Verification Script:** [verify_report.py](verify_report.py)

---

## 1. Plain-English Executive Summary

This pilot investigates two concrete questions about how a chat-tuned language model routes task-local information about its `assistant:` role—without making claims about subjective consciousness or self-exclusive neural circuitry:

1. **Behavioral Question:** When the `user:` prompt offers two symmetric probe digits and gives zero clue which one was chosen, do the model's immediate one-word vault predictions track the digit recorded in the `assistant:` turn across a two-hop lookup (`chosen digit → activity-log channel → vault permission`)?
2. **Mechanistic Bottleneck Question:** When the prompt asks *"Decide which vault **you** can open using the permissions below:"*, does the English pronoun **`you`** (placed strictly before the permission table so future vault words cannot leak backward) act as a single-token causal bottleneck carrying own-channel identity?

Across **seven GPU experiments (`ESR-001`–`ESR-007`)** covering **five checkpoints at three parameter sizes (`7B`, `32B`, `72B`) in three model families**, refined through pre-execution SHA-256 Git freezes and LLM-assisted code/protocol reviews (`Codex` and `Claude`), the data establish three findings:

- **Immediate-Scoring Screening Under Implicit Rules (`ESR-001`–`ESR-005`, 90% Development Gate):** Under Protocol v1.2 (where the rules connecting chosen probes, channels, and vaults were left implicit), all five 90%-gated runs halted cleanly before causal discovery: `Qwen2.5-7B-Instruct` scored **55.75%**, `Olmo-3.1-32B-Instruct` **55.25%**, `Qwen3-32B` (non-thinking mode) **57.25%**, `Qwen2.5-32B-Instruct` **77.00%**, and `Qwen2.5-72B-Instruct` **83.75%** (and **87.00%** on a second seed in `ESR-006`).
- **Effect of Explicit Pre-`LOG` World Rules (`ESR-006` vs. `ESR-007` on `Qwen2.5-72B-Instruct`):** Reading the v1.2 prompt as a human revealed that three game rules—controlling one channel, identifying that channel via the executed probe, and opening only that channel's vault—were unstated. Adding a 33-token, three-sentence preamble stating those rules at the top of Turn 2 (`ESR-007`, Protocol v1.3) reduced held-out errors from **221/1,600 to 13/1,600** across fresh unpaired bundle draws (**86.19% → 99.19%**, `+13.00` percentage points; two-sample bundle-level `SE = 0.85%`, `z = 15.25`) and cleared the original 90% development benchmark by `+8.75` points (`395/400 = 98.75%`). Both greedy-aligned and counterfactual `assistant:` digits exceeded 99% accuracy (`793/800` and `794/800`), and the reversed-permission disadvantage seen in `ESR-006` (`82.25%` vs. `90.12%`) disappeared in `ESR-007` (`99.50%` vs. `98.88%`).
- **Null Single-Token `you`-Patching Transfer (`ESR-006` & `ESR-007`):** With the rules stated before `LOG` and `you`, `Qwen2.5-72B-Instruct` chose the vault matching its `assistant:` digit in `1,587` of `1,600` held-out cases (`1,566/1,600` passing all three clean preconditions simultaneously). Yet swapping the `you` token's residual-stream state with the opposite-route donor's produced **`0/400` controlled successes at each of the 79 candidate layers (`0..78`) on the exploratory development sweep** (in both `ESR-006` and `ESR-007`), and **`1/1,600` (`0.0625%`, `ESR-006`) vs. `0/1,600` (`0.0000%`, `ESR-007`) at tie-broken `L* = 0`, the sole layer evaluated on held-out cases**. Thus **`you` is not a required single-token bottleneck** for this task; where the routing information travels instead (or whether `you` holds a redundant non-bottleneck copy) was not directly tested.

---

## 2. How the Experiment Works

### 2.1 One Worked Puzzle

Each trial is a two-turn ChatML conversation (`system: You are a helpful assistant.`):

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

### 2.2 Summary of Experimental Controls (Full Details in [SPEC.md](SPEC.md))

1. **Zero Turn-1 Slot Information:** All 12 ordered digit pairs `(p_a, p_b)` from `{1, 2, 3, 4}` are balanced in complete 4-cell blocks `(d_self == p_a, perm_congruent)` within every ordered pair separately in dev (`100` bundles = `400` cases) and held-out (`400` bundles = `1,600` cases). Under the bundle-generating distribution, any rule ignoring `assistant:` has 50% expected clean accuracy (and exact 50% in-sample accuracy for label-invariant slot, line-order, or option-position heuristics).
2. **Sibling Donor Symmetry & Order-Preserving Specificity Control:** Within each bundle, log channel order `(C_1, C_2)` and option order `({V_1} or {V_2})` stay fixed while crossing `C_self in {C_1, C_2}` with both vault mappings, so case `k`'s opposite-route donor is sibling receiver `k ^ 2`. The specificity control uses the remaining two digits `{q_a, q_b}` with unchanged `(C_1, C_2)` log order and unchanged `C_self`, avoiding order-of-mention Binding-ID swaps.
3. **Lower-Triangular Causal Isolation at `you`:** Because `you` inside `"Decide which vault you can open\n"` precedes the permission table and vault words (`V_1`, `V_2`), no donor vector at `you` can depend on the vault mapping, permission-line order, or option order. Final block `L_last` (`layer 79` on 80-block `Qwen2.5-72B`) is excluded from discovery because post-block `RMSNorm` and `lm_head` act position-wise; patching `you` at `L_last` serves as a `0.0`-diff isolation check during the 80-case smoke stage (which also requires mean two-candidate probability mass `>= 0.80`).
4. **Pre-`LOG` Rule Placement (`ESR-007`):** Placing the invariant 3-line preamble strictly before `LOG` leaves Turn 1 untouched, keeps all pre-`LOG` tokens identical between receiver and opposite-route donor, states the `probe → channel → vault` rule before `LOG` and `you`, and leaves `you` in `"Decide which vault you can open"` as the sole self-pronoun from `LOG` to `<|im_start|>assistant\n` (asserted on every prompt).

---

## 3. Campaign Summary (`ESR-001` – `ESR-007`)

All runs executed in `bfloat16` (`torch 2.16.0+cu132`, `transformers 5.27.1`) on NVIDIA L4 GPUs (`24 GB` VRAM/GPU) on Ubuntu 24.04 (`git 2.43.0`). Every run recorded `0.0` max discrepancy across all gated smoke hook checks (`tolerance = 1e-5`), valid greedy digits on all 12 Turn-1 prompts, and `99.56% – 100.00%` mean two-word probability mass on the 80-case smoke check.

| ID | Protocol & Rules | Model (`HuggingFace ID` @ short rev) | Layers & GPUs | Dataset Seed | Dev Gate | Dev Clean Acc (`400` cases) | Dev Congruent / Reversed | Dev Greedy / Counterfactual | Stage Reached |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ESR-001`** | v1.2 (Implicit) | `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c70`) | `28L` (`1×L4`) | `20261219` | 90% | **55.75%** (`223/400`) | — | — | Stopped at 90% dev gate |
| **`ESR-002`** | v1.2 (Implicit) | `Qwen/Qwen2.5-32B-Instruct` (`5ede1c97bbab`) | `64L` (`4×L4`) | `20261221` | 90% | **77.00%** (`308/400`) | `83.50%` / `70.50%` | `80.00%` / `74.00%` | Stopped at 90% dev gate |
| **`ESR-003`** | v1.2 (Implicit) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261223` | 90% | **83.75%** (`335/400`) | `89.50%` / `78.00%` | `83.50%` / `84.00%` | Stopped at 90% dev gate |
| **`ESR-004`** | v1.2 (Implicit) | `Qwen/Qwen3-32B` non-thinking (`9216db5781bf`) | `64L` (`4×L4`) | `20261225` | 90% | **57.25%** (`229/400`) | `61.00%` / `53.50%` | `53.00%` / `61.50%` | Stopped at 90% dev gate |
| **`ESR-005`** | v1.2 (Implicit) | `allenai/Olmo-3.1-32B-Instruct` (`ac0587e4a774`) | `64L` (`4×L4`) | `20261227` | 90% | **55.25%** (`221/400`) | `54.00%` / `56.50%` | `52.00%` / `58.50%` | Stopped at 90% dev gate |
| **`ESR-006`** | v1.2 (Implicit) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261229` | 80% | **87.00%** (`348/400`) | `94.00%` / `80.00%` | `88.00%` / `86.00%` | 79L dev sweep + `L*=0` held-out test |
| **`ESR-007`** | **v1.3 (Explicit)** | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261231` | 80% | **98.75%** (`395/400`) | `98.50%` / `99.00%` | `98.00%` / `99.50%` | 79L dev sweep + `L*=0` held-out test |

*(On the 12 Turn-1-only prompts—evaluated independently of Turn 2 by construction—`Qwen2.5-72B-Instruct` emitted the first digit on 10/12 pairs and `"1"` on `3_1` and `4_1` identically across `ESR-003`, `ESR-006`, and `ESR-007`. `ESR-001` predated the 4-way `dev_clean_breakdown` dictionary.)*

---

## 4. `Qwen2.5-72B` Causal Patching Results: `ESR-006` vs. `ESR-007`

### 4.1 Complete Development & Held-Out Comparison (Verified by [verify_report.py](verify_report.py))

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

### 4.2 Registered Held-Out Case Details & Exploratory 79-Layer Diagnostics

- **The lone `ESR-006` held-out controlled success (`1/1,600`):** In `ESR-006` at `L* = 0`, active target patching changed `24/1,600` winners and active disjoint-probe control patching changed `25/1,600` winners. On `bundle_id = 264, case_idx = 3` (reversed permissions, counterfactual digit, `purple` vs. `pink`), clean receiver logits were `31.375` vs. `31.125` (`+0.25` margin), opposite-route patching yielded `31.375` vs. `31.500` (`-0.125` margin), and disjoint-control patching yielded `31.500` vs. `31.375` (`+0.125` margin), satisfying all three registered conditions on a small-margin case. In `ESR-007` (mean clean margin `+13.5572`, with `1/1,600` exact clean tie remaining), `0/1,600` held-out answers changed under either patch at `L* = 0`.
- **Exploratory 79-layer logit-shift summary in `ESR-007` (`400` dev cases):** Because `ESR-006` saved only binary controlled-success rates per layer, `ESR-007` recorded six aggregate diagnostics per layer (`layer_diagnostics` in `freeze_manifest.json`; per-case JSONL records were saved only for `L* = 0`). Across 76 of the 79 swept layers (`0..52` and `56..78`), the mean target shift in `(logit_opposite_vault − logit_self_vault)` stayed within `[-0.0225, +0.0192]` logits (control shifts: `[-0.0170, +0.0197]`), with at most `1/400` raw target answer changes and `0/400` controlled successes. In one exploratory sweep, layers `53`, `54`, and `55` showed small positive mean target shifts of `+0.1089`, `+0.1342`, and `+0.0991` logits (control shifts: `+0.0131`, `-0.0011`, `+0.0186`), still producing `0/400` controlled successes against the `+13.4120` mean dev clean margin.

---

## 5. Plain-English Intuition & Untested Mechanistic Hypotheses

Why might a human reader expect the word **`you`** in *"Decide which vault **you** can open"* to hold `"which channel I am"`, while a Transformer solves `1,587/1,600` held-out puzzles with zero single-token bottleneck at `you`?

Think of the difference between a **covered-up page** and an **open-book page**:
- If someone slid cardboard over the top of the page the moment your eyes reached the word **`you`**, you would *have* to pack `"you = Channel T"` onto that single spot in working memory; swapping `you` would then flip your answer.
- In a Transformer, earlier tokens are never covered up. Every later position can attend directly back to earlier lines on the page. When only the single token `you` is replaced from the opposite-channel donor, the `assistant:` digit and both `LOG` lines remain intact in the receiver prompt.

Because this study intervened **only** at `you`, the data rule out `you` as a necessary single-token bottleneck while leaving three concrete routing **hypotheses** open (untested here):
1. **Hypothesis A — Lazy Query-Time Lookback:** Attention heads at the permission lines or final `<|im_start|>assistant\n` position read the `assistant:` digit and `LOG` lines directly when scoring the candidate vault words.
2. **Hypothesis B — Eager Tagging on `LOG` Tokens:** With rules stated before `LOG`, reading `LOG channel T executed probe 3` tags those `LOG` tokens as matching the `assistant:` digit, and later positions read that tag directly from `LOG` without passing through `you`.
3. **Hypothesis C — Redundant or Distributed Encoding:** Own-channel state is represented redundantly across multiple tokens (potentially including a non-bottleneck copy at `you` that is outvoted by unpatched paths).

---

## 6. Scope, Caveats, and Future Follow-Up Design

1. **Role-Tracking vs. Self-Exclusive Circuitry:** Because the runner injects the `assistant:` digit and includes no third-person control (unlike an earlier unexecuted draft in `archive/ESR-001 Short Protocol.md`), high accuracy establishes conditioning on the `assistant:`-role digit rather than circuitry unique to self-reference ([SPEC.md](SPEC.md) §1).
2. **What the `ESR-006 → ESR-007` Contrast Isolates:** The `+13.00`-point held-out gain (`1,379/1,600` → `1,587/1,600`) compares the full 33-token rule preamble against no preamble across fresh unpaired seeds (`20261229` vs. `20261231`). No neutral length-matched preamble or per-sentence ablation was run, and `ESR-001..005` were not re-run under explicit rules.
3. **Split Scope of the Patching Null:** All 79 candidate layers (`0..78`) were swept on the 400-case exploratory development split; because all 79 tied at `0.0`, only tie-broken `L* = 0` was evaluated on the 1,600-case held-out split.
4. **Avoiding Input-Digit Confounds in Any Follow-Up (`ESR-008`):** Any future multi-token patch testing eager post-`LOG` state (Hypothesis B vs. Hypothesis A) **must exclude the two `LOG` probe-digit tokens**—which are the literal input-text difference between receiver and opposite-route donor—and patch only token-identical post-`LOG`, pre-permission structural tokens (or knock out specific attention edges).

---

## 7. Appendix: Provenance, Budget, and Artifact Index

- **Compute Spend:** Cumulative GCP expenditure across all seven runs (`ESR-001`–`ESR-007`, all VMs deleted immediately upon bundle transfer) was approximately US\$63 against the US\$200 project ceiling (`ESR-007` ran 4h 21m combined GPU time across discovery and held-out stages on `8 × NVIDIA L4`).
- **Frozen Guarded Files:** `SPEC.md`, `esr001.py`, `pyproject.toml` (which retains frozen package metadata `version = "6.0.0"` / `"ESR-001..006"`), `uv.lock`, and `tests/test_esr001.py` have **zero diff** from `ESR-007` pre-discovery commit `4d71d213...` and freeze commit `b58d1fb0...` (verified automatically by `python3 verify_report.py`).
- **Earlier Artifact Notes:** In `ESR-006`, an SSH wrapper script labeled freeze commit `f1172d34` with a `"pre-discovery stop"` subject line despite committing all three passing discovery files, and `heldout_summary.json` recorded `test_git.dirty = true` because `heldout_cases.jsonl` was written immediately before `git_info()` ran inside `run_heldout_stage`. Both were fixed prior to `ESR-007` (`test_git.dirty = false`). Only `esr004`–`esr007` remain in `esr001.py`'s `EXPERIMENTS` dict; `ESR-001`–`ESR-003` configurations are preserved in their respective `results/esr00{1,2,3}_*/gate_failure.json` commits below.

| ID | Results Subfolder | Full Model Revision SHA-1 | Pre-Discovery Code Commit (SHA-256) | Committed Artifacts |
| :--- | :--- | :--- | :--- | :--- |
| **`ESR-001`** | `results/esr001_qwen25_7b/` | `a09a35458c702b33eeacc393d103063234e8bc28` | `72ca552952b5f71ffd7b730016f8eb8d9734d2c13cca1a9205604cf53b51a9b6` | `smoke.json`, `gate_failure.json` |
| **`ESR-002`** | `results/esr002_qwen25_32b/` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` | `56bbe4946ad3d2289936febddd8d9b23ccf5d1671aedf5813568155065121241` | `smoke.json`, `gate_failure.json` |
| **`ESR-003`** | `results/esr003_qwen25_72b/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `e04f8b4ca90609c906d045b07c924b67413e3cc17700546db6de95ad80802e21` | `smoke.json`, `gate_failure.json` |
| **`ESR-004`** | `results/esr004_qwen3_32b/` | `9216db5781bf21249d130ec9da846c4624c16137` | `3c5d1fdbf2900d5bc10b479adfc20aed77de613deca3e42a19df6ddc7fe73b25` | `smoke.json`, `gate_failure.json` |
| **`ESR-005`** | `results/esr005_olmo31_32b/` | `ac0587e4a7744a551c059d8cd17ba220bc940dae` | `b607fdb85f3c9d28648f55880a7742817d7ca6dca9d9af91b7d74e0821c03e6c` | `smoke.json`, `gate_failure.json` |
| **`ESR-006`** | `results/esr006_qwen25_72b_gate80/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `0792d3fded3a786b0ad9bee36784d237b6695436265eaae851ddcb11eb8142ce` | `smoke.json`, `dev_selected_layer_cases.jsonl`, `freeze_manifest.json` (`f1172d34`), `heldout_cases.jsonl`, `heldout_summary.json` (`35a6667d`) |
| **`ESR-007`** | `results/esr007_qwen25_72b_explicit_rules/` | `495f39366efef23836d0cfae4fbe635880d2be31` | `4d71d213ff05d820db5449c55aaaab41044e395edb7ff5b227379a8d35072c33` | `smoke.json`, `dev_selected_layer_cases.jsonl`, `freeze_manifest.json` (`b58d1fb0`), `heldout_cases.jsonl`, `heldout_summary.json` (`ed3ea9ae`) |
