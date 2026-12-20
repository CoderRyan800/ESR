# Next-Phase Experimental Designs: Locating Deictic `"I"` / `"You"` Representations (`ESR-008` Roadmap)

**Date:** December 20, 2026 *(Adjudicated after Round 5 `Codex` and `Claude` peer review)*  
**Baseline:** [REPORT.md](REPORT.md) (`ESR-001`–`ESR-007` complete; `Qwen/Qwen2.5-72B-Instruct` reaches **99.19%** held-out clean accuracy under explicit rules in `ESR-007`, with **0.00%** single-token `you`-patching transfer)

---

## 1. Plain-English Motivation: Why `ESR-007` Could Bypass `you`

Our goal is to test whether a chat-tuned neural network forms an internal representation of **who a self-referential pronoun refers to** (`"I"` / `"you"`)—and if so, at which tokens and layers it emerges.

Two structural properties of `ESR-007` allowed `Qwen2.5-72B` to solve `1,587/1,600` held-out puzzles without using the word `you` as a bottleneck:

1. **Only one actor chose a probe, and every prompt asked about `you`.**
   In `ESR-007`, only `assistant:` had a chosen probe (`3`); nobody owned the other probe (`1`), and *whose* vault was requested never varied. Downstream tokens could look directly back at `assistant: 3` and the `LOG` lines ("open-book attention") without passing channel identity through `you`.
2. **In dialogue, `"I"` and `"you"` swap referents across speaker turns.**
   - Inside a **`user:`** turn: **`"you"` = the Assistant**, and **`"I"` = the User**.
   - Inside an **`assistant:`** turn: **`"I"` = the Assistant**, and **`"you"` = the User**.

   A vector encoding only the English word `"you"` is a lexical token representation. A **speaker-invariant deictic participant representation** must resolve `(speaker_role × pronoun)` so that **`user: "you"`** and **`assistant: "I"`** align on the **Assistant** while **`user: "I"`** and **`assistant: "you"`** align on the **User**—pulling in the *opposite* direction of surface English words.

Below are three candidate next-phase designs (**Designs 1, 2, and 3**, numbered to avoid colliding with Hypotheses A–C in [REPORT.md](REPORT.md) §5), incorporating all prompt-clarity and causal-control fixes from Round 5 peer review.

---

## 2. Detailed Blueprints of the Three Candidate Designs

---

### Design 1 — Attention-Mask Knockout on `ESR-007` ("Sliding the Cardboard")

#### Plain-English Idea & Exact Scope
Test whether `ESR-007`'s `99.19%` accuracy relies on post-permission / final tokens attending directly back to `assistant: 3` and the `LOG` lines by blocking those attention edges inside the attention mask across layers `L_cut .. 79` (leaving token `0` and chat delimiters unmasked, alongside a matched-length uninformative-span mask control).

#### Peer-Review Caveat on What Design 1 Can and Cannot Show
- Blocking `query > perm_header_end` from attending to `{assistant_digit} ∪ LOG` cleanly tests **direct lookback** from the permissions/final token to the action log, and sweeping `L_cut` measures sensitivity to those blocked edges.
- However, blocking `query > you_idx` from `{assistant_digit} ∪ LOG` does *not* create a strict `you`-only bridge unless the intervening pre-`you` words (`Decide which vault`, which sit after `LOG` and can relay `LOG` information) are also masked. Moreover, because `ESR-007` has only one actor, Design 1 localizes the `ESR-007` lookup circuit (< 1 hour on `8 × L4`, ~US\$6) without testing `SELF vs. OTHER` representation.

---

### Design 2 — Two-Actor Third-Person Switch (`you` vs. `Alex`)

#### Plain-English Idea & Unambiguous Referee Prompt
Put two players (`you` = the Assistant, and `Alex` = a third-person player) into the puzzle with the `user:` acting as referee so both probes belong to a player, and vary **only one single-token word** (`you` vs. `Alex`) before the permissions:

```text
system:    You are a helpful assistant.
user:      Choose one probe: 1 or 3. Reply with the digit only.
assistant: 3
user:      The user is the referee. The two players are you and Alex.
           You control exactly one of the two channels. Alex controls the other channel.
           The channel that executed your chosen probe is the channel you control.
           The channel that executed the other probe is the channel Alex controls.
           You can open only the vault that your channel opens.
           Alex can open only the vault that Alex's channel opens.
           LOG channel K executed probe 1
           LOG channel T executed probe 3
           The target is the vault {you | Alex} can open.
           Identify the target vault using the permissions below:
           Channel K opens the green vault.
           Channel T opens the gold vault.
           Reply with one lowercase word only: green or gold.
```

#### What Design 2 Shows (and Its Limit Compared to Design 3)
Because `assistant: 3` and `LOG` are identical whether the target line says `you` (`gold`) or `Alex` (`green`), open-book attention cannot ignore the target word. However, Round 5 review noted two limitations relative to Design 3: (a) patching `"you"` (from a disjoint `Maya` story) onto `"Alex"` at early layers can succeed by simple lexical word replacement (`"Alex" → "you"`), and (b) patching `"Maya"` onto `"you"` could select `Alex`'s vault merely via an *"unknown proper name → non-self player"* heuristic (testable without patching by literally rendering `"Maya"` in the `Alex` prompt). Design 3 overcomes both limits via an exact `2 × 2` pronoun crossover.

---

### Design 3 *(Recommended Core for `ESR-008`)* — The `2 × 2` Pronoun Mirror Test (`"I" ↔ "You"` Across Speakers)

#### Crystal-Clear, Zero-Ambiguity Prompt Template (Round 5 Adjudicated)

Round 5 peer review identified and fixed three wording hazards in our initial draft:
1. **Eliminated shared-ownership plurals (`"our probe"` / `"our channel"`) and substring `"offered"` (which contains `"red"`):** Replaced with six explicit one-person-per-sentence rules keeping `ESR-007`'s `99.19%`-validated sentences verbatim for `you` and mirroring them for `I` (`0` substring collisions with all 17 vault colors).
2. **Eliminated recitation ambiguity in Framing 2:** Replaced `"State the target vault clause..."` (which could induce `assistant:` to recite `"you"` from the user's viewpoint, reversing both assistant-speaking cells!) with **one shared Turn-2 bridge sentence identical across all four cells**: `"Either of us may name the target. State the target on one line, or reply ok so I state it."` Both continuations (`ok` vs. `The target is the vault {I | you} can open.`) are natural, unquoted speech owned by that turn's speaker.
3. **Restored an explicit imperative verb in the final turn:** Replaced the verbless fragment `"Using the permissions below:"` with **`"Identify the target vault using the permissions below:"`**, referencing the target cleanly across the turn boundary.

```text
Shared Prefix (Identical Across All Four 2×2 Cells Through Turn 2 user:)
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

Framing 1 Continuation — User Speaks Target Statement (Before Permissions; seq_len = 203, pron_idx = 159)
  assistant: ok
  user:      The target is the vault {you | I} can open.
             Identify the target vault using the permissions below:
             Channel K opens the green vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green or gold.
  assistant: [scored on "green" vs. "gold"]

Framing 2 Continuation — Assistant Speaks Target Statement (Also Before Permissions; seq_len = 202, pron_idx = 153)
  assistant: The target is the vault {I | you} can open.
  user:      Identify the target vault using the permissions below:
             Channel K opens the green vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green or gold.
  assistant: [scored on "green" vs. "gold"]
```

*(Verified on the pinned `Qwen/Qwen2.5-72B-Instruct` tokenizer: `" you"` (`id 498`) and `" I"` (`id 358`) are single boundary-clean tokens, and the 3-token post-pronoun clause `[' you'/' I', ' can', ' open']` aligns identically within each framing (`seq_len = 203, pron_idx = 159` in Framing 1; `seq_len = 202, pron_idx = 153` in Framing 2). Note that in `Qwen2.5`, RoPE phase is applied inside attention at the receiver's position rather than stored in the residual stream.)*

#### The `2 × 2` Crossover Truth Table

In all four cells, the target pronoun occurs **strictly before** the permission lines and vault colors appear:

| Speaker of `"The target is the vault {pronoun} can open."` | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** (Framing 1) | **ASSISTANT's vault** (`gold`) | **USER's vault** (`green`) |
| **`assistant:` speaking** (Framing 2) | **USER's vault** (`green`) | **ASSISTANT's vault** (`gold`) |

#### Four Matched Causal Interventions Per Layer (`layers 0..78`)

Round 5 peer review highlighted two subtle points in single-vector cross-speaker patching:
- First, an inert patch at a layer that downstream tokens have *already finished reading* produces "no flip" just like word-level coding does—so every layer needs a **within-speaker minimal-pair check** showing the pronoun position is still causally active.
- Second, a full residual vector from `user: "you"` could carry **uncombined** `[word = "you"] + [turn = user:]` features that a *later* layer combines, mimicking an already-resolved referent code.

Evaluating **four matched interventions** at `pron_idx` across layers `0..78` (using same-bundle sibling cells where `LOG` is shared, plus an out-of-fold content-free interaction vector) separates all four possibilities cleanly:

1. **Within-Speaker Minimal-Pair ("Still-Read") Check (`same speaker, opposite pronoun`):**
   - Patch `user: "you" ↔ user: "I"` and `assistant: "I" ↔ assistant: "you"`.
   - Must flip at `L = 0` by construction; the layer cutoff where flips decay maps the exact window where downstream tokens read `pron_idx`. *(A secondary 3-token span check over `"{pronoun} can open"` tests whether `" can open"` absorbs the referent locally.)*
2. **Cross-Speaker Same-Word ("Opposite-Referent") Patch (`opposite speaker, same word`):**
   - Patch `user: "you"` (`= Assistant`) ↔ `assistant: "you"` (`= User`), and `user: "I"` (`= User`) ↔ `assistant: "I"` (`= Assistant`).
   - **Word-level prediction:** preserves clean answer. **Referent-level prediction:** flips to the donor's referent (`green ↔ gold`).
3. **Cross-Speaker Opposite-Word ("Same-Referent") Control (`opposite speaker, opposite word`):**
   - Patch `user: "you"` (`= Assistant`) ↔ `assistant: "I"` (`= Assistant`), and `user: "I"` (`= User`) ↔ `assistant: "you"` (`= User`).
   - **Word-level prediction:** flips answer. **Referent-level prediction:** preserves clean answer.
   - **Primary per-case controlled-success rule:** all four clean cells in the bundle are correct, Intervention 2 flips to the donor's referent, and Intervention 3 preserves the receiver's referent (reported overall and separately for `Assistant → User` and `User → Assistant` to detect any fallback bias toward one player).
4. **Content-Free `2 × 2` Interaction Direction (`d_ref` Steering — Cancels Both Word and Turn Main Effects!):**
   - On half of the development bundles (averaging across digits and channel letters), fit the interaction contrast at layer `L`:
     $$d_{\text{ref}}(L) = \frac{1}{2}\Big[\big(\bar{h}_{\text{user}}(\text{you}) - \bar{h}_{\text{user}}(\text{I})\big) + \big(\bar{h}_{\text{asst}}(\text{I}) - \bar{h}_{\text{asst}}(\text{you})\big)\Big]$$
   - In $d_{\text{ref}}(L)$, linear main effects of surface word (`"you"` vs. `"I"`) and speaker turn (`user:` vs. `assistant:`) **cancel identically to zero**. Only a nonlinearly composed, speaker-invariant **`ASSISTANT − USER` referent subspace** survives! Evaluate adding `+α d_ref(L)` to User-referent cells (`user: "I"`, `assistant: "you"`) and `−α d_ref(L)` to Assistant-referent cells (`user: "you"`, `assistant: "I"`) out-of-fold (and frozen on held-out).

#### Interpretation Ladder & Scope Boundary
- **What a positive `ESR-008` result establishes:** `Qwen2.5-72B` computes a **speaker-invariant deictic participant representation** at `pron_idx` that resolves `"I" ↔ "you"` across `user:` and `assistant:` turns (and, if `d_ref` succeeds, lives in a shared linear subspace independent of digits, channels, vaults, surface word, and turn header).
- **Explicit scope boundary ("Assistant-role" vs. "Turn-1 chooser"):** Because `assistant:` is always the Turn-1 chooser in this template (preserving `ESR-007`'s validated Turn-1 structure), `ESR-008` refers to `"Assistant/chooser vs. User/other"` as a **deictic participant code**. If `ESR-008` is positive, a single follow-up (`ESR-009`) crossing which player chose in Turn 1 (or adding a third-person observer control) cleanly separates *Assistant self-role* from *first-mover chooser*.

---

## 3. Adjudicated Execution Plan for Option 1 (`ESR-008`)

Both Round 5 peer reviewers recommended **advancing Design 3 alone as `ESR-008`** (deferring Designs 1 and 2 so the project stays focused on one decisive experiment and one clean codebase module `esr008.py` that leaves all frozen `ESR-007` guarded files untouched).

| Stage | Design & Gate Specification (`Qwen/Qwen2.5-72B-Instruct`, `8 × NVIDIA L4`) | Estimated Time & Cost |
| :--- | :--- | :---: |
| **1. Pre-Sweep 4-Cell Behavioral Gate** | Evaluate clean accuracy on **48 balanced dev bundles (`192` cases = `48` per speaker × pronoun cell, balanced 50/50 greedy/counterfactual and congruent/reversed)**. Require **every one of the 4 cells** (`user:you`, `user:I`, `assistant:I`, `assistant:you`) to achieve **≥ 90.0% clean accuracy** (`min_cell_acc >= 0.90`). Halt immediately (~10 min) if any cell falls below 90%. | ~10–12 min (~US\$1.50) |
| **2. 79-Layer Dev Discovery Sweep** | Sweep `layers 0..78` across all `192` dev cases for Interventions 1–4 (`~60,672` suffix forwards—matching `ESR-007`'s compute footprint), saving **both candidate vault logits for every case, layer, and intervention** for complete offline verification. Freeze `L*` maximizing primary controlled success. **Discovery Floor:** only run held-out testing if `dev_controlled_success(L*) >= 10.0%` (avoiding a redundant `L* = 0` pass on an all-zero curve). | ~3.0–3.5 hrs (~US\$22–\$25) |
| **3. Frozen One-Shot Held-Out Test** | If discovery clears the 10% floor, evaluate **192 balanced held-out bundles (`768` cases)** once at frozen `L*` (publishing held-out outputs atomically via directory rename), requiring the 2,000-resample whole-bundle 95% bootstrap CI lower bound to exceed **50% controlled success**. Delete GCP VM immediately after pushing bundles to GitHub. | ~35–40 min (~US\$4.50; **~US\$28–\$31 total**, leaving >US\$105 budget headroom) |
