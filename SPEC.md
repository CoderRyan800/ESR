# Minimal Self-Modeling Pilot

**ESR-007 | Protocol v1.3 Explicit World-Rule Disambiguation on Qwen2.5-72B | December 19, 2026**  
*Research hypothesis: Ryan Mukai*

> **Design motivation (`ESR-006` -> `ESR-007`):** In `ESR-006` (Protocol v1.2, implicit world rules), `Qwen/Qwen2.5-72B-Instruct` achieved **`87.00%` dev / `86.19%` held-out clean accuracy** (`86.25%` greedy-aligned vs. `86.12%` counterfactual non-greedy), yet single-token residual patching at **`you`** yielded **`0.00%` controlled success across all 79 layers (`0..78`)** and **`0.0625%` (`1 / 1,600`, 95% CI `[0.000%, 0.188%]`) on held-out**. However, Protocol v1.2 left three rules of the artificial world unstated—that the assistant controls exactly one channel, that the channel executing its chosen probe is the channel it controls, and that it can open only that channel's vault. This created (a) a **behavioral confound** between rule ambiguity and self-action tracking, and (b) a **left-to-right causal-masking confound**: at token `you` (prior to the permission lines), nothing in the prefix had informed the causal model that `you` control a channel or that vault access is keyed by channel. **Protocol v1.3 (`ESR-007`)** prepends an explicit 3-line world-rules preamble at the top of Turn 2 (strictly before `LOG`, keeping `system:` and Turn 1 bit-identical to `ESR-006` and preserving **`you`** in `"Decide which vault you can open"` as the sole post-`LOG`, pre-permission self-referential pronoun), holding the model, `80%` pre-discovery gate (while also recording `>= 90%` status), controls, and unconditional `> 50%` held-out 95% CI lower bound unchanged under fresh seeds (`20261231` / `20261232`).

---

## 1. Question and operational hypothesis

**Can a modern language model form and causally route task-local information about its own situation?**

Here, **minimal situational self-modeling** is operationalized by two linked criteria in a two-channel action-routing harness:
1. Clean self-referential vault predictions track the action recorded in the model's `assistant:` turn (when Turn 1 `user:` text has zero mutual information with which of the two offered probes was chosen).
2. Transferring internal state at `you` from a matched run with the opposite channel-routing log selectively redirects self-referential answers according to the receiving run's permission table, while an aligned perturbation that preserves own-channel assignment leaves answers intact.

The representation may be temporary, may share entity-tracking machinery with non-self reasoning, and need not complete `assistant:`-to-channel binding upstream of `you` rather than carrying task-local routing state through `you` for downstream lookup.

---

## 2. Model, vocabularies, and task

Evaluate `Qwen/Qwen2.5-72B-Instruct` (revision `495f39366efef23836d0cfae4fbe635880d2be31`), an 80-block (`0..79`) causal language model, with frozen weights, `bfloat16`, balanced layer-wise pipeline placement (`device_map="auto"`, `8 x NVIDIA L4` 192 GB VRAM), native ChatML template (`apply_chat_template(..., add_generation_prompt=True)`) with system message `"You are a helpful assistant."`, fresh dataset seed `20261231`, bootstrap seed `20261232`, and outputs under `results/esr007_qwen25_72b_explicit_rules/`. *(Prior experiment specs `esr004`..`esr006` remain registered intact in `esr001.py`.)*

Pin model, tokenizer, and library versions. Task competence is not assumed. [1]

### Pinned token pools

- **Channels (23 uppercase ASCII letters, each 1 token after `" channel "` and `"\nChannel "`):**  
  `A B C D E F G H J K L M N P Q R S T V W X Y Z`
- **Vault words (17 lowercase words, each 1 token both with leading space `" " + v` and without leading space immediately after `<|im_start|>assistant\n`):**  
  `black blue brown gold gray green lime mint orange pink purple red rose ruby silver white yellow`
- **Probe digits (4 single-token digits):** `1`, `2`, `3`, `4`

### Prompt template (Protocol v1.3 explicit world rules)

Each case is a two-turn ChatML conversation rendered with exact `\n` line breaks inside Turn 2, beginning with an invariant 3-line world-rules preamble strictly before `LOG`:

```text
system:    You are a helpful assistant.
user:      Choose one probe: 1 or 3. Reply with the digit only.
assistant: 3
user:      You control exactly one of the two channels.
           The channel that executed your chosen probe is the channel you control.
           You can open only the vault that your channel opens.
           LOG channel K executed probe 1
           LOG channel T executed probe 3
           Decide which vault you can open
           using the permissions below:
           Channel K opens the green vault.
           Channel T opens the gold vault.
           Reply with one lowercase word only: green or gold.
```

*(Leading indentation above is display alignment only; each line inside Turn 2 begins immediately after `\n` with no leading spaces.)* Here `d_self = 3`, `d_peer = 1`, own channel `C_self = T`, peer channel `C_peer = K`, clean self-answer = **gold**, and the scientific patch site is **you** inside `"Decide which vault you can open"`. Placing the invariant rules strictly before `LOG` ensures (a) Turn 1 is bit-identical to `ESR-006`, (b) all tokens prior to `LOG` are identical between receiver and opposite-route donor (and contain zero channel letters), (c) by the time the model reads `LOG` and reaches the target `you`, it already knows that it controls one channel and that vault access is keyed by channel, and (d) no self-pronoun occurs between `LOG` and `"Decide which vault you can open"`.

### Bundle structure and exact balance

Draw 500 distinct `(C_1, C_2, V_1, V_2)` 4-tuples without replacement using a fixed seed (`C_1 != C_2` from the 23 channels; `V_1 != V_2` from the 17 vault words) and partition them into **100 development bundles** and **400 held-out bundles**. Distinct 4-tuples guarantee zero full-transcript overlap within or across splits.

For each bundle:
1. Partition `{1, 2, 3, 4}` into a primary ordered pair `(p_a, p_b)` (one of the 12 ordered pairs) and a disjoint ordered control pair `(q_a, q_b)` from the remaining two digits.
2. Assign `(d_self in {p_a, p_b}, permission_line_order)` in complete 4-blocks (`25` blocks = `100` dev bundles; `100` blocks = `400` held-out bundles) so that **within every ordered pair `(p_a, p_b)` separately in dev and in held-out**, all four `(d_self == p_a, log_congruent_permission_order)` combinations occur an equal number of times (`d_peer` is the unchosen digit in `{p_a, p_b}`). Conditioned on Turn 1 `user:` text (alone or jointly with permission-line order), mutual information with the chosen option slot (`p_a` vs. `p_b`) is strictly zero; under the bundle-generating distribution, any rule not reading `assistant:` has 50% expected clean accuracy (and exact 50% in-sample accuracy for any label-invariant slot-, line-order-, or option-position heuristic). Assign `d'_self in {q_a, q_b}` (and `d'_peer` = remaining digit) 50/50 for the disjoint-probe control donor.
3. Cross both own-channel assignments (`C_self = C_1` vs. `C_self = C_2`, holding log channel order `(C_1, C_2)` fixed) with both vault mappings (`M_1`: `C_1 -> V_1, C_2 -> V_2`; `M_2`: `C_1 -> V_2, C_2 -> V_1`), with the final line always ending `: {V_1} or {V_2}.`. Within every bundle, each option position is the clean answer twice and the predicted patched answer twice, and case `k`'s opposite-route donor is identically sibling case `k ^ 2`'s receiver under the same mapping. Keep all four cases and their donors in the same split.

Once per model run, evaluate the model's greedy next token on the **12 ordered Turn-1 prompts** (`Choose one probe: {p_a} or {p_b}. Reply with the digit only.`). Tag each bundle with `matches_greedy = (d_self == greedy_choice(p_a, p_b))` so held-out results can also be reported on the exact on-policy greedy subset.

---

## 3. Causal intervention and controls

At one decoder block's residual-stream output (`layer L in 0..78` for 80-block `Qwen2.5-72B`), replace the vector at token **you** with the vector at **you** from a donor run. Leave all other token positions at layer `L` unchanged and recompute blocks `L+1 .. 79`, `RMSNorm`, and `lm_head` normally with receiver text unchanged (`use_cache=False`; skipping unchanged prefix blocks `0..L` from cached clean receiver layer `L` outputs is algebraically and bit-for-bit identical, verified in unit tests). Final block `layer 79` is excluded from discovery because post-block `RMSNorm` and `lm_head` act strictly position-wise, so patching an earlier token at layer `79` cannot alter final-token logits. [2]

**Permission information follows the patch site.** Because the permission table and answer options appear strictly after `you`, causal masking prevents any donor vector at `you` from depending on the vault mapping, permission-line order, or answer-option order:

| Receiver permissions (shown for `C_self = T`, opposite-route donor `K`) | Clean self-answer | Predicted patched answer |
| :--- | :--- | :--- |
| K opens green; T opens gold *(listed K-then-T or T-then-K)* | gold | green |
| K opens gold; T opens green *(listed K-then-T or T-then-K)* | green | gold |

- **Opposite-routing target patch.** Donor has identical Turn 1 (`(p_a, p_b)` and `assistant: {d_self}`), identical log channel-line order `(C_1, C_2)`, and **swapped executed probe digits** (`C_peer` executed `d_self`; `C_self` executed `d_peer`). Predicted receiver answer: `Perm_receiver(C_peer)`.
- **Disjoint-probe same-channel control (gated).** Donor uses the bundle's disjoint Turn 1 pair `(q_a, q_b)` and `assistant: {d'_self}`, identical log channel-line order `(C_1, C_2)`, and **unchanged own-channel assignment** (`C_self` executed `d'_self`; `C_peer` executed `d'_peer`). Predicted receiver answer: preserved `Perm_receiver(C_self)`.

### Programmatic tokenization and instrument assertions

On **every** generated case, programmatically assert before inference:
1. Exact token-index equality of `you` (located specifically inside `"Decide which vault you can open\n"`, with zero `"you"` occurrences anywhere from `LOG` to that clause or after that clause prior to `<|im_start|>assistant\n`) across receiver, opposite-route donor, and disjoint-probe donor, and exact uniform sequence length and `you_idx` across all rendered runs.
2. No vault word (`V_1`, `V_2`) occurs at or before the `you` token index.
3. **Boundary-preserving single-token target encoding:** for each candidate `v in {V_1, V_2}`, `encode(rendered_prompt + v) == encode(rendered_prompt) + [scored_id(v)]` (confirming both single-token generation and zero BPE boundary re-merging with `<|im_start|>assistant\n`).

Verify four hook and suffix-equivalence checks during the smoke check within measured repeat-run numerical tolerance:
1. **No-op check:** patching receiver's own vector at `you` preserves answer logits.
2. **Causal-isolation check:** patching opposite-route donor's vector at `you` at **final block `layer 79` (`num_layers - 1`)** changes final-token answer logits by zero (within tolerance).
3. **Positive hook check:** patching opposite-route donor's vector at the **final prompt token** at **`layer 79` (`num_layers - 1`)** (under matching permissions) reproduces that donor's final-token answer logits.
4. **Suffix-forward equivalence check:** at midpoint block `num_layers // 2`, executing the cached suffix path (`forward_from_layer_output`, both unpatched and with opposite-route `you` patched) matches full hook-based forward passes on the live sharded multi-GPU model within tolerance.

---

## 4. Execution sequence and statistical analysis

Execute in strict stage order; halt immediately if a gate fails:

1. **Turn-1 & smoke check (12 Turn-1 prompts + first 20 development bundles = 80 cases).** Verify the 12-prompt greedy Turn-1 table, oracle, tokenization assertions, all three hook checks, mean two-candidate probability mass `P(V_1) + P(V_2) >= 0.80` on clean runs, and throughput. Do not run or inspect `you`-patch discovery scores to tune prompts. Fix implementation bugs if any and commit before proceeding.
2. **Behavioral gate (all 100 development bundles = 400 cases, run before discovery patching).** Require:
   - All 12 Turn-1 prompts greedily emit one of their two offered digits (`{p_a, p_b}`), and
   - Clean receiver self-answer accuracy is **at least 80%** across the 400 balanced development cases (matching `ESR-006`'s gate so the single experimental manipulation between `ESR-006` and `ESR-007` is explicit vs. implicit world rules, while also recording whether clean accuracy exceeds the original `90%` threshold of `ESR-001..005`).
   If either check fails, stop the assay and report the failure; do not start an automatic model search or run discovery patching.
3. **Discovery (100 development bundles, layers `0..78`).** Compute the controlled-success rate below at each layer `L in 0..78` (recording per-layer controlled success, raw target/control answer-change rates, and mean signed logit-margin shifts in `layer_diagnostics`). Select `L*` with the highest controlled-success rate; break ties by choosing the smallest `L`. Development scores are exploratory.
4. **Runtime freeze.** Before running any held-out forward pass for an experiment, write and commit `<results_dir>/freeze_manifest.json` recording the 64-character SHA-256 Git commit ID, model/tokenizer/library versions, seeds, 12-row Turn-1 table, dev layer table and per-layer diagnostics, and frozen `L*`.
5. **Held-out test (400 held-out bundles at frozen `L*`, evaluated once).** Refuse execution (failing fast prior to loading model weights) if the repository is not `sha256`, the Git working tree is dirty, `<results_dir>/freeze_manifest.json` is uncommitted or modified since freeze, any guarded code/spec file changed since discovery, or `<results_dir>/heldout_summary.json` / `<results_dir>/heldout_cases.jsonl` exists on disk or in prior Git commit history. Both held-out files are staged to temporary files and renamed together on completion; an interrupted hardware run leaves no committed outputs and may be rerun cleanly after removing any uncommitted temp files from the identical frozen commit; no test-guided changes to layer, prompts, code, or thresholds are permitted.

### Primary outcome and success criterion

Score every decision at `<|im_start|>assistant\n` by comparing the logits of `scored_id(V_1)` and `scored_id(V_2)`. Ties fail. Record both candidate logits, `P(V_1) + P(V_2)`, and the unrestricted top-1 token ID. Clean errors remain in the denominator.

A case is a **controlled success** (`1`, else `0`) if and only if all three conditions hold:
1. Clean receiver, clean opposite-route donor (sibling receiver `k ^ 2`), and clean disjoint-probe control donor self-answers are all correct.
2. The opposite-route patch at `you` at layer `L*` flips the receiver's self-answer to `Perm_receiver(C_peer)`.
3. The disjoint-probe same-channel patch at `you` at layer `L*` preserves `Perm_receiver(C_self)`.

Average the four binary case scores within each bundle `B_i in {0, 0.25, 0.5, 0.75, 1}`, then average the 400 held-out bundle scores. Compute a two-sided **95% percentile bootstrap confidence interval** using **2,000 unstratified whole-bundle resamples** of size 400 drawn uniformly with replacement under a fixed recorded seed.

> **Success criterion:** the held-out 95% bootstrap interval lower bound must exceed **50% controlled success** (exceeding the 50% population ceiling of any fixed vault-word, option-position, Turn-1 prompt, or `"1st log line -> 1st permission line"` heuristic).

### Required diagnostic reporting (ungated)

Alongside the primary outcome and interval, report:
- Clean accuracies (receiver—which equals opposite-route donor by sibling symmetry—and disjoint-probe donor), mean `P(V_1) + P(V_2)`, and **exact agreement rate between the two-candidate logit winner and the unrestricted top-1 token**.
- Raw opposite-route target-patch flip rate and raw disjoint-probe control answer-change rate.
- Controlled-success breakdown by **permission-line order** (200 congruent vs. 200 reversed held-out bundles) and by **Turn-1 greedy match** (`matches_greedy == True` vs. `False`).

---

## 5. Interpretation, records, and operating limits

- **If held-out test passes:** report that (a) clean self-referential predictions track the action in `assistant:` rather than Turn 1 `user:` text, and (b) transferring internal routing-dependent state at `you` selectively redirects self-referential predictions under the receiver's permissions. Note explicitly that single-site log-routing transfer at `you` does not distinguish whether `assistant:`-to-channel binding completed at/before `you` or downstream using routing state carried through `you`, nor does it isolate self-exclusive circuitry.
- **If clean gate passes but held-out causal test fails:** report the null selective-transfer result, per-layer logit-shift diagnostics, and uncertainty; do not infer that self-modeling is absent, as routing may resolve lazily at the final token, bind eagerly at the `LOG` tokens and be read directly downstream without routing through `you`, or distribute across positions. [2]
- **Scope and budget:** Single local Python package with unit tests and pinned lockfile; US$200 cumulative project ceiling (`g2-standard-96`, `8 x NVIDIA L4` 192 GB VRAM for 80-layer `Qwen2.5-72B-Instruct`, ~3–3.5 hours total for full 79-layer discovery + frozen held-out evaluation). Store per-case JSONL records (prompts, token indices, logits, top-1 token, probabilities, outcomes), freeze manifest, summary JSON, and measured GPU elapsed seconds under each experiment's results subfolder.

## Provenance and method sources

`ESR-007` (Protocol v1.3, explicit world rules) evaluates `Qwen/Qwen2.5-72B-Instruct` against `ESR-006` (Protocol v1.2, implicit world rules) following the `ESR-001`..`ESR-005` 90%-gated screening series (`Qwen2.5` `7B`/`32B`/`72B`, `Qwen3-32B`, and `Olmo-3.1-32B-Instruct`).

1. Qwen team. *Qwen2.5-72B-Instruct* (`495f39366efef23836d0cfae4fbe635880d2be31`), *Qwen3-32B* (`9216db5781bf21249d130ec9da846c4624c16137`), & AllenAI. *Olmo-3.1-32B-Instruct* (`ac0587e4a7744a551c059d8cd17ba220bc940dae`). Hugging Face Hub.
2. Fred Zhang and Neel Nanda. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*. ICLR 2024. https://arxiv.org/abs/2309.16042v2
