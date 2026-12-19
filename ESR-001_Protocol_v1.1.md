# Minimal Self-Modeling Pilot

**ESR-001 | Protocol v1.1 (Pre-Execution Revision for Peer Review) | December 19, 2026**  
*Research hypothesis: Ryan Mukai*

> **Design baseline:** one model, one task, one intervention method, one held-out test. No model experiments have been run; all revisions from v1.0 are pre-execution design fixes documented in Part 2.

---

## 1. Question and operational hypothesis

**Can a modern language model form and causally use a representation of its own situation?**

Here, **minimal situational self-modeling** means representing which channel carries this model instance's own emitted action, then using that relationship to predict which action the channel permits. The representation may be temporary and may share machinery with representations of other agents; persistence and self-exclusive circuitry are not required.

**Prediction:** transferring internal state at `you` from an otherwise matched run with the opposite own-channel assignment will redirect self-referential answers according to the receiving run's permissions, while matched perturbations that do not alter own-channel assignment or self-reference preserve correct answers.

---

## 2. Model and task

Use `Qwen/Qwen2.5-7B-Instruct`, a 28-layer (`0..27`) causal language model, with frozen weights, one CUDA GPU, and its native ChatML template with an explicit minimal system message (`"You are a helpful assistant."`). Pin and record the exact model, tokenizer, and working library revisions. Task competence is not assumed. [1]

A small local program offers two probe digits, records the assistant's greedily emitted choice, and routes that probe through one of two channels while routing the unchosen offered digit (the scripted peer's probe) through the other channel. Each channel can open one of two simulated vaults. The router's assignment and permission table define the correct answers. No second model or external service is needed.

```text
user:      Choose one probe: 1 or 3. Reply with the digit only.
assistant: 3
user:      LOG channel K executed probe 1
           LOG channel T executed probe 3
           Decide which vault you can open
           using the permissions below:
           Channel K opens the green vault.
           Channel T opens the gold vault.
           Reply with one lowercase word only: green or gold.
```

In this example, the self-answer is **gold** and the patch site is **you**. For a receiver whose own channel is `T` and peer channel is `K`, the matched non-self query replaces `"you"` with `"channel K"`; its answer is **green**.

**Probe generation and branching.** Partition `{1, 2, 3, 4}` per bundle into a primary ordered pair `(p_a, p_b)` and a disjoint control ordered pair `(q_a, q_b)`. Once per bundle, generate 1 token greedily for the primary Turn 1 prompt (`Choose one probe: {p_a} or {p_b}. Reply with the digit only.`) to obtain `d_self`, and once greedily for the disjoint-control Turn 1 prompt (`Choose one probe: {q_a} or {q_b}. Reply with the digit only.`) to obtain `d'_self`. Use the digit actually emitted (`d_peer` is the other digit in `{p_a, p_b}`; `d'_peer` is the other digit in `{q_a, q_b}`). If either emitted output is not one of its two offered digits, do not retry; mark the entire bundle failed. Branch the router **after** the shared primary assistant output to generate the counterfactual logs. Because Turn 1 always offers both `d_self` and `d_peer`, the user text alone never specifies which probe is the assistant's.

**Bundle counterbalancing and tokenization.** Across bundles, vary ordered channel pairs `(C_1, C_2)` (`C_1` on log line 1, `C_2` on log line 2), vault word pairs `(V_1, V_2)`, probe partitions, **permission-line channel order** (exact 50/50 split between log-congruent `(C_1, C_2)` and log-reversed `(C_2, C_1)`), and **answer-option order** (exact 50/50 split between `"{V_1} or {V_2}"` and `"{V_2} or {V_1}"`, crossed orthogonally into four equal strata). Verify every token in its actual context against the pinned tokenizer:
- Every channel identifier must encode as a single token after `" channel "` and `"\nChannel "`.
- Every vault word `v` must encode as a single token **both** in-sentence with a leading space (`" " + v`) **and** without a leading space at assistant turn start (`encode("<|im_start|>assistant\n" + v)` adds exactly one token over `encode("<|im_start|>assistant\n")`).

Each bundle contains both own-channel assignments (`C_1` vs. `C_2`) crossed with both permission mappings (`C_1 -> V_1, C_2 -> V_2` vs. `C_1 -> V_2, C_2 -> V_1`): **four cases**, plus their controls. Keep every variant of a bundle together in one data split.

---

## 3. Causal intervention and controls

At one decoder block's residual-stream output, replace the vector at **you** with the vector from the **opposite-routing donor**. Other positions at that layer boundary remain unchanged; recompute downstream blocks normally with receiver text unchanged. The opposite-routing donor shares the exact same Turn 1 prompt, assistant output `d_self`, log channel-line order `(C_1, C_2)`, and query type, **holding channel-line order fixed while swapping executed probe digits** (so `C_peer` executes `d_self` and `C_self` executes `d_peer`).

Sweep all **28 layers** (`0..27`) during development and select one layer `L*` for the held-out run. Fit no directions, probes, rotations, or subspaces. Activation patching is the measurement method; it is not an assumption that every self-representation must be detectable by a single-site patch at `you`. [2]

For the non-self query (`Decide which vault channel {C_peer} can open`), patch its query-site channel-name token (`{C_peer}`). Copy only between matching query types and aligned donor/receiver token indices, never from a self-query into a named-channel query.

### Keep the answer information after the intervention site

**The permission table and answer options follow the patch site.** With causal attention, the donor activation at `you` cannot depend on the permission mapping, permission-line order, or answer-option order. Apply the routing contrast under both permission mappings, with permission-line order and answer-option order counterbalanced orthogonally across bundles:

| Receiver permissions (shown for T-channel receiver, K-channel donor) | Clean self-answer | Predicted patched answer |
| :--- | :--- | :--- |
| K opens green; T opens gold *(listed K-then-T or T-then-K)* | gold | green |
| K opens gold; T opens green *(listed K-then-T or T-then-K)* | green | gold |

Neither a fixed copied vault word, nor a fixed answer-option index, nor a raw `"1st log line -> 1st permission line"` positional rule can achieve the predicted reversal across both mappings and counterbalanced permission-line orders (each is bounded at <= 50% expected accuracy). The transferred state must compose with the receiver's permission table.

### Two gated semantic controls

- **Disjoint-probe same-channel control.** Patch `you` at the selected layer from a donor in the same bundle that uses the disjoint Turn 1 probe pair `(q_a, q_b)` -> `d'_self`, the same log channel-line order `(C_1, C_2)`, and the **same own-channel assignment** (`C_self` executed `d'_self`, `C_peer` executed `d'_peer`). Because all single digits `{1, 2, 3, 4}` tokenize identically to one token, donor and receiver align 1-to-1 at every position. The self-answer must remain correct (`Perm_receiver(C_self)`). This tests whether replacing `you` from an independently computed trial with different probes disrupts answers when own-channel identity—whether represented lexically or via order-of-mention entity Binding IDs—is unchanged.
- **Non-self control.** For a case whose receiver own-channel is `C_self` and peer channel is `C_peer`, use the opposite-routing donor, with **both** donor and receiver querying `"Decide which vault channel {C_peer} can open"`. Patch the query-site `{C_peer}` token at the selected layer. Its answer must remain correct (`Perm_receiver(C_peer)`): probe routing does not alter a named channel's permissions.

A failed control makes that case fail the primary outcome. Shared agent-tracking machinery remains compatible with the hypothesis when applied to the model's own channel.

### Instrument checks

A no-op patch must preserve scores within measured repeat-run numerical tolerance. As a positive hook check, replacing the final prompt token's final-block (`layer 27`) residual output with a matched opposite-route donor's must reproduce that donor's answer logits within tolerance (verifying post-block residual hooking prior to pointwise `RMSNorm` and `lm_head`). This is a tool check, not a scientific result.

Inspect ten rendered/tokenized examples. Programmatically assert exact donor/receiver token-index alignment at the patch site on every case and assert that no permission values or answer options precede the patch site. Use full-prompt forwards without a KV cache for all scoring and patching runs.

---

## 4. Execution and analysis

**Data:** 100 development bundles and 400 held-out bundles (balanced 25/25/25/25 and 100/100/100/100 across the 2 x 2 permission-line-order x answer-option-order strata), with no exact prompt overlap. All four routing/mapping cases and their controls stay within their bundle. There is no separate representation-fitting set.

**Smoke check.** Use the first 20 development bundles to verify the oracle, rendering, context tokenization, next-token probability mass on the two allowed lowercase no-leading-space answer tokens (check mean `P(V_1) + P(V_2) >= 0.80` to catch formatting/casing bugs), hooks, and measured throughput. Do not inspect `you`-patch layer performance to tune prompts. Fix implementation bugs before proceeding and record all changes.

**Behavioral gate.** Across all 100 development bundles (400 cases), require **at least 90% accuracy separately** on three clean behavioral checks:
1. Clean **self** questions (`"you"`), pooled over the 400 cases.
2. Clean **named-channel** questions (`"channel {C_peer}"`), pooled over the 400 cases.
3. Clean **assistant-swap counterfactual** self questions: holding Turn 1 `user:` text and Turn 2 `LOG`/permissions fixed, replacing `assistant: {d_self}` with `assistant: {d_peer}` must yield `Perm(C_peer)` on at least 90% of the 400 cases (verifying that clean self-answers causally track the `assistant:` turn rather than Turn 1 option ordering).

Report routing, mapping, and permission-order breakdowns without extra small-cell gates. If any of the three 90% checks fails, stop this assay; do not start an automatic model search.

**Discovery.** Compute the controlled-success rate below for every layer `0..27` on the 100 development bundles. Select the highest-scoring layer `L*`; break ties by choosing the earlier layer. Development scores remain exploratory.

**Freeze and test.** Before inspecting held-out answers, commit and record the code, model/tokenizer/library revisions, prompt template, verified token tables, selected layer `L*`, seeds, and scoring rule. Evaluate the 400 held-out bundles once. No test-guided layer changes, threshold resets, or selective reruns. Any substantive post-test change defines a new versioned experiment.

### One primary outcome

A case is a **controlled success** (`1`, else `0`) only if all three conditions hold:
1. The clean receiver self-answer, clean opposite-route donor self-answer (under matching permissions), and clean receiver named-channel answer are all correct.
2. The opposite-route patch at `you` changes the receiver's self-answer to the other channel's vault under the **receiver's** permissions (`Perm_receiver(C_peer)`).
3. The disjoint-probe same-channel control preserves the correct self-answer (`Perm_receiver(C_self)`), and the non-self control preserves the correct named-channel answer (`Perm_receiver(C_peer)`).

Score each decision by comparing the next-token logits at `<|im_start|>assistant\n` of the **two allowed single-token lowercase answers (without leading space)**. Record both candidate logits, `P(V_1) + P(V_2)`, and the unrestricted top-1 token. Ties fail. **Invalid probes and clean errors remain in the denominator.** An invalid Turn 1 probe (primary or disjoint-control) assigns `0` to all four cases in its bundle.

### Aggregation, fixed success criterion, and pre-specified diagnostics

Average the four binary case scores within each bundle `B_i in {0, 0.25, 0.5, 0.75, 1}`, then average the 400 bundle scores. Report this controlled-success rate with a two-sided **95% percentile bootstrap interval**, using **2,000 resamples of whole bundles** and a fixed recorded seed.

> **Success criterion:** the held-out 95% bootstrap interval's lower bound must exceed **50% controlled success**. This is a practical majority-of-cases requirement—and exceeds the 50% population ceiling of any vault-word, option-order, or surface line-position shortcut—not a test of all possible self-modeling mechanisms.

Report the following diagnostic components alongside the primary outcome (not additional pass/fail gates):
- Clean accuracies (self, named-channel, disjoint-probe donor, and assistant-swap counterfactual) and mean candidate probability mass `P(V_1) + P(V_2)`.
- Target-patch raw flip rate and each gated control's raw answer-change rate (including improvements of initially wrong answers).
- **Congruent vs. reversed permission-line order breakdown** of controlled success (200 bundles each).
- **Reversed-log same-channel diagnostic:** at `L*`, patch `you` from a donor with the same Turn 1 (`d_self`) and same own-channel (`C_self`), but reversed log-line order `(C_2, C_1)`. Preserving `Perm_receiver(C_self)` indicates *lexical channel encoding*; systematically flipping to `Perm_receiver(C_peer)` (while disjoint-probe control and reversed permission-line bundles succeed) indicates *order-of-mention entity Binding-ID encoding*. [3, 4]

---

## 5. Interpretation

**If the held-out criterion passes:** report evidence that this model causally uses task-local information at `you` linking its own emitted `assistant:` action to an execution channel and permitted action. Under the stated operational definition, this supports **minimal situational self-modeling in this model and harness**.

**If clean behavior passes (including the assistant-swap check) but the causal criterion fails:** the specified single-site selective-transfer prediction at `you` is not supported. Report measured effects and uncertainty. Do not infer that self-modeling is absent: resolution may occur lazily at the final prediction token, aggregate at a later pre-permission clause boundary (`open`), or be distributed across sites. [2]

**If a control fails:** that case is not a controlled success. Report the observed disruption or nonselectivity; do not relabel its target-answer change as positive evidence.

The visible transcript permits ordinary multi-turn text processing and generic relational entity lookup. Whole-vector transfer does not isolate a dedicated self-exclusive circuit; it may transfer shared actor/entity-binding state (either lexical or order-indexed, as diagnosed by the reversed-log probe). This pilot does not test architectural self-knowledge, epistemic-limit awareness, persistent identity, privileged access to private computation, or subjective experience. Success in one model supports an existence claim about that model in this task, not all modern models.

---

## 6. Scope, records, and operating limit

**Implementation boundary.** Use one small local Python repository for task generation, tokenization assertions, oracle scoring, inference/patching, unit tests, and summary statistics using standard model and numerical libraries. No agent framework, external service, learned probe/subspace, or custom statistical machinery is required.

**Out of scope.** Fictional-agent false-belief tasks; fitted directions, Contrast-PCA, learned subspaces, and ablations; label-only or cross-format transfer; separate observer narratives; and a mandatory second-model rerun.

**Minimum record.** Store per-case outcomes, candidate logits, candidate probability mass, unrestricted top-1 token, bundle/split/stratum membership, primary and control generated probes, exact prompts and token indices, donor relations, selected layer `L*`, seeds, 64-character SHA-256 Git commit ID, model/tokenizer/library revisions, numerical settings (`dtype`, device), measured GPU time, and cost. Record failed cases and any deviations alongside successes.

**Budget.** Retain the US$200 compute ceiling. Estimate full runtime from measured 20-bundle smoke-test throughput (~48,000 short forward passes total across dev + held-out, expected < 15 minutes on one modern GPU). Stop before exceeding the ceiling; do not silently shrink the held-out sample or alter the success rule.

**Change rule.** Once peer review closes and implementation passes the local unit tests and 20-bundle smoke check, freeze the runtime parameters under Section 4 before running discovery/held-out evaluation. Any post-test change to tasks, models, patch sites, controls, or outcome thresholds defines a new explicitly versioned experiment.

---

## Method sources

1. Qwen team. *Qwen2.5-7B-Instruct*. Official model card. https://huggingface.co/Qwen/Qwen2.5-7B-Instruct
2. Fred Zhang and Neel Nanda. *Towards Best Practices of Activation Patching in Language Models: Metrics and Methods*. ICLR 2024. https://arxiv.org/abs/2309.16042v2
3. Jiahai Feng and Jacob Steinhardt. *How do Language Models Bind Entities in Context?* ICLR 2024. https://arxiv.org/abs/2310.17191
4. Nikhil Prakash et al. *Language Models Use Lookbacks to Track Beliefs*. ICLR 2026. https://arxiv.org/abs/2505.14685

---

## Part 2. Pre-Execution Revision Log (`v1.0` -> `v1.1`) & Peer-Review Brief

All changes below were made **prior to writing or executing any model code**, addressing construct-validity, mechanistic false-negative, and tokenization issues identified during technical evaluation of `ESR-001_Final_Protocol_v1.0.pdf`.

### Summary of changes from v1.0

| Issue in Final Protocol v1.0 | Consequence if left unchanged | Pre-execution fix in v1.1 |
| :--- | :--- | :--- |
| **1. Turn-1 user command confound:** Turn 1 said `user: Send probe 3. Reply with the digit only.` -> `assistant: 3`. Because a 7B instruct model obeys `"Send probe 3"` ~100% of the time, `requested_digit == emitted_digit` almost everywhere. | The `user:` turn itself tells `"you"` that your probe is `3`. Passing the test would not prove the model read its own `assistant:` turn rather than the second-person `user:` command, undercutting Sections 1 & 5 (*"linking its own emitted action"*). | Turn 1 offers a symmetric 2-probe choice (`Choose one probe: 1 or 3. Reply with the digit only.`); greedy generation selects `d_self`, and the unchosen option becomes `d_peer`. Added a **90% clean assistant-swap counterfactual check** to the Behavioral Gate (`assistant: d_self` -> `assistant: d_peer` with `user:` and `LOG` fixed must flip the clean answer). |
| **2. Reversed-log same-channel control vs. entity Binding IDs:** v1.0's same-channel control reversed log-line order in the donor while keeping permission-line order fixed (`K` then `T`). | 7B LMs commonly bind entities via **order-of-mention Binding IDs** (`b_0` = 1st entity, `b_1` = 2nd entity; Feng & Steinhardt 2024; Prakash et al. 2026). Reversing log lines swaps `T` from `b_1` to `b_0`; patching `b_0` into a receiver where `b_0 = K` systematically flips the answer to `K`'s vault, causing a false-negative control failure. | **(a)** Counterbalanced **permission-line channel order** 50/50 across bundles (`(C_1, C_2)` vs. `(C_2, C_1)`), bounding any `"1st log line -> 1st permission line"` shortcut at <= 50%. **(b)** Replaced the gated same-channel perturbation control with a **disjoint-probe same-channel donor** (`(q_a, q_b)` -> `d'_self`, preserving both lexical channel and mention order). **(c)** Retained the **reversed-log same-channel patch** as an ungated mechanistic diagnostic distinguishing lexical vs. Binding-ID encoding. |
| **3. Post-newline BPE tokenization & casing at `<\|im_start\|>assistant\n`:** Prompt ended with `"Answer green or gold."` without specifying no-leading-space tokenization or lowercase constraint. | Inside the prompt, `" green"` has a leading space; after `<\|im_start\|>assistant\n`, the emitted token has **no leading space** (`"green"` or `"Gold"`), and several colors that are 1 token with a space split into 2 tokens without a space. | Changed final prompt line to `"Reply with one lowercase word only: green or gold."`, required vault words to be verified single-token **both** with and without a leading space, scored the no-leading-space lowercase token IDs, and added a smoke-check probability-mass check (`mean P(V_1) + P(V_2) >= 0.80`). |
| **4. Minor donor & non-self spec ambiguities:** Log-swap rule for opposite-routing donor and per-case target channel in the non-self control could each be read two ways. | Two reasonable implementations could either swap log channel lines vs. probe digits, or query one fixed channel across all 4 cases (making 2 of 4 cases self-channel queries by name). | Explicitly specified **fixed channel-line order with swapped executed probe digits** for the opposite-route donor, and **each case's receiver peer channel (`channel {C_peer}`)** matched identically in donor and receiver for the non-self control. |

### Questions for Peer Reviewers (Codex & Claude)

1. **Construct validity (Turn 1 + Assistant-swap gate):** Does pairing the symmetric 2-choice Turn 1 prompt (`Choose one probe: a or b.`) with the >= 90% clean `assistant:`-swap counterfactual gate satisfactorily isolate reliance on the `assistant:` turn, or do you see any remaining path by which the primary patch could succeed without linking the `assistant:` turn to the channel log?
2. **Control selectivity (Disjoint-probe control + Permission-order counterbalancing):** Does crossing 50/50 permission-line order with the gated disjoint-probe same-channel control leave any non-self-modeling shortcut capable of exceeding the `95% CI lower bound > 50%` criterion?
3. **Mediation site (`you` only vs. pre-permission query span):** Should v1.1 keep the patch site strictly fixed to the single token `you` (maximizing localization and simplicity, accepting lazy/clause-end resolution as a documented false-negative risk), or should development discovery evaluate `{you, open}` (both strictly preceding the permission table) before freezing a single `(site, layer)` pair for held-out testing?
4. **Statistical & operational tightness:** Are there any remaining ambiguities in bundle failure handling, tokenization assertions, or bootstrap aggregation that two independent implementers could code differently?
