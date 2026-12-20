# Next-Phase Experimental Designs: Hunting for `"I"` and `"You"` Inside the Neural Network

**Date:** December 20, 2026  
**Prerequisite Baseline:** [REPORT.md](REPORT.md) (`ESR-001` – `ESR-007` completed; `Qwen/Qwen2.5-72B-Instruct` achieves **99.19%** held-out clean accuracy under explicit rules in `ESR-007`, with **0.00%** single-token `you`-patching transfer)

---

## 1. Plain-English Overview: Why `ESR-007` Is a Launchpad, Not the End of the Search

Our goal is to find out whether a large language model forms an internal representation of **"self" (`"I"` / `"you"` = the Assistant)**—and if so, **where** (at which tokens and which layers) that representation lives.

At first glance, `ESR-007`'s `0.00%` transfer when transplanting the word **`you`** might make it seem like no localized self-representation exists. Look closer, however, at **two design features of `ESR-007` that allowed the neural network to leave `you` unused**:

1. **Only one actor chose a probe, and the question *always* asked about `you`.**
   In `ESR-007`, the AI (`assistant:`) chose a probe digit (`3`), while nobody owned the other probe (`1`). Every single prompt ended by asking which vault **`you`** could open. Because *whose* vault was being requested never varied, the word `you` never had to act as a selector switch—and because the entire prompt remained visible in causal self-attention ("open-book attention"), downstream tokens could read `assistant: 3` and the `LOG` lines directly without routing channel identity (`T` vs. `K`) through `you`.

2. **In dialogue, `"I"` and `"you"` are perspective shifters, not fixed labels.**
   In human conversation (and ChatML transcripts), `"I"` and `"you"` swap referents every time the speaker turn changes:
   - Inside a **`user:`** turn: **`"you"` = the Assistant**, and **`"I"` = the User**.
   - Inside an **`assistant:`** turn: **`"I"` = the Assistant**, and **`"you"` = the User**.

   A vector that merely encodes the English word `"you"` is just a dictionary/grammar token. A genuine internal **self-representation** inside a chat model must represent **who the actor is (`ASSISTANT-SELF` vs. `USER/OTHER`)**—unifying **`"you"` (when spoken to)** with **`"I"` (when speaking)** even though the surface English words swap places.

Below are three concrete experimental designs—**Experiments A, B, and C**—that build directly on `ESR-007`'s verified 99.19%-accurate world while closing the open-book bypass so any internal `"SELF"` representation has to reveal itself.

---

## 2. Detailed Blueprints of the Three Candidate Experiments

---

### Experiment A — "Sliding the Cardboard" (Attention-Mask Knockout on `ESR-007`)

#### Plain-English Idea
In [REPORT.md](REPORT.md) Section 5, we hypothesized that `ESR-007` bypassed `you` because downstream tokens (the permission lines and final `<|im_start|>assistant\n` decision token) looked directly back up the open page at `assistant: 3` and the `LOG` lines.

Inside a Transformer, we can test that hypothesis directly by **sliding a piece of cardboard into the attention mask**: for every token position *after* `you`, we block attention keys on the `assistant:` digit and the `LOG` lines while leaving `you` (and the rules and permissions) completely visible.

#### Exact Intervention & Controls
- **Dataset:** Re-use `ESR-007`'s exact Protocol v1.3 prompts (`seq_len = 133`, `you_idx = 94`, `Qwen/Qwen2.5-72B-Instruct`).
- **Target Knockout Mask:** For query positions `q > you_idx` (`95 .. 132`), mask out attention to key positions `k in {assistant_digit_idx} ∪ [log_start .. log_end]` across layers `L_cut .. 79` (allowing normal attention in layers `0 .. L_cut - 1`). Never mask token `0` (`<|im_start|>` attention sink) or chat-template delimiters.
- **Two Masking Variants:**
  1. *Minimal Event Knockout:* Block `q > perm_header_end` from attending to `{assistant_digit} ∪ LOG`, testing direct lookback from permissions/final token to the action log.
  2. *Strict `you`-Only Bridge:* Block `q > you_idx` from attending to `{assistant_digit} ∪ LOG`, forcing any surviving signal to pass through `you` (or pre-`LOG` tokens, which hold zero channel letters).
- **Matched-Length Negative Control:** Block an equal number of uninformative boilerplate tokens (e.g., `"Reply with the digit only."`) for `q > you_idx` to confirm that generic attention-softmax perturbation leaves clean accuracy near ~99%.
- **Layer Cutoff Sweep (`L_cut in {0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80}`):**
  - At `L_cut = 0` (blocked at all 80 layers), if accuracy drops from **99.2% → ~50%**, direct open-book lookback is causally proven.
  - The cutoff window where accuracy climbs from `~50%` back to `~99%` pinpoints the **exact layer range where downstream tokens read `assistant:` and `LOG`**.

#### Scope & Limitation of Experiment A
Experiment A proves *where* the single-actor `ESR-007` circuit reads the page, and is fast (< 1 hour on `8 × NVIDIA L4`, ~US\$6). However, because `ESR-007` still has only one actor in the room, Experiment A alone does not separate `"SELF"` from generic single-entity tracking. Experiments B and C address that directly.

---

### Experiment B — "Two Actors in the Room" (Cross-Story `SELF` vs. Third-Person `OTHER` Switch)

#### Plain-English Idea
Put **two actors** into the puzzle so *both* offered probes belong to somebody:
1. In Turn 1, the AI (`assistant:`) chooses one probe (e.g., `3` out of `1 or 3`).
2. Turn 2 states that **Partner Alex** took whichever offered probe the AI did not choose (`1`), and that each actor controls the channel executing their probe and opens only that channel's vault.
3. Compare two prompts that are **100% word-for-word identical everywhere**—same Turn 1, same `assistant: 3`, same `LOG` lines (`K → 1`, `T → 3`), same permissions (`K → green`, `T → gold`)—except for **one single-token word** before the permission table:
   - **Self Query:** `Decide which vault you can open` → **`gold`** (Assistant's channel `T`)
   - **Other Query:** `Decide which vault Alex can open` → **`green`** (Partner Alex's channel `K`)

#### Why Open-Book Bypassing Cannot Defeat Experiment B
Looking directly back at `LOG` and `assistant: 3` **cannot** bypass the target word (`you` vs. `Alex`), because `LOG` and `assistant: 3` are **identical** in both prompts! Both probes (`1` and `3`) were executed, and both vaults (`green` and `gold`) belong to valid actors; the **only** token in the entire transcript specifying *whose* vault to report is `you` vs. `Alex`.

#### Tokenizer Alignment & Cross-Story Disjoint Transplant
Verified on the pinned `Qwen/Qwen2.5-72B-Instruct` tokenizer (`495f39366efef23836d0cfae4fbe635880d2be31`), `" you"` (`id 498`) and partner names `" Alex"` (`8515`), `" Maya"` (`50344`), `" Liam"` (`60642`), and `" Sara"` (`42920`) are all **exact single boundary-clean tokens**, keeping total `seq_len` and `target_idx` uniform across all runs.

To ensure zero leakage of digits, channels, vault colors, or even specific partner names, the donor comes from a **completely disjoint story**:
- **Receiver Story 1:** Partner = `Alex`, probes = `{1, 3}`, channels = `{K, T}`, vaults = `{green, gold}`.
- **Donor Story 2:** Partner = `Maya`, probes = `{2, 4}`, channels = `{D, N}`, vaults = `{ruby, blue}`.

At each layer `L in 0..78`, test two cross-story single-token interventions at `target_idx` (strictly before permissions):
1. **`OTHER → SELF` Transplant (`Donor "you"` from `Maya` story → `Receiver "Alex"` in `Alex` story):**
   - Clean receiver answer: `green` (Alex's vault).
   - Predicted patched answer: **`gold` (Assistant's own vault)**, with same-role control (`Donor "Maya"` → `Receiver "Alex"`) preserving `green`.
2. **`SELF → OTHER` Transplant (`Donor "Maya"` from `Maya` story → `Receiver "you"` in `Alex` story):**
   - Clean receiver answer: `gold` (Assistant's vault).
   - Crucial mechanistic test: at early lexical layers, `"Maya"` encodes the specific name string `"Maya"` (which does not appear in the `Alex` prompt). If at middle/late layers `"Maya"` flips the `Alex` receiver cleanly from `gold → green` (Alex's vault!), it proves the network mapped `"Partner Maya"` into a **name-invariant `"NON-SELF PARTNER"` role representation**!

---

### Experiment C — "The Pronoun Mirror Test" (`2 × 2` Deictic `"I" ↔ "You"` Perspective Reversal)

#### Plain-English Idea
Experiment C is the sharpest test of whether an internal **"SELF (the Assistant)"** representation exists independent of surface English words.

Put **the User** and **the Assistant** in the puzzle together (*"We each control one of the two channels. I took whichever offered probe you did not choose..."*). Then place the exact same target clause—**`"Target: the vault {you | I} can open."`**—**strictly before the permission table**, spoken either inside a **`user:`** turn or inside an **`assistant:`** turn:

```text
Framing 1: User Speaks Target Clause (Before Permissions)
  system:    You are a helpful assistant.
  user:      Choose one probe: 1 or 3. Reply with the digit only.
  assistant: 3
  user:      We each control one of the two channels.
             I took whichever offered probe you did not choose.
             Each of us controls the channel that executed our probe.
             Each of us can open only the vault that our channel opens.
             LOG channel K executed probe 1
             LOG channel T executed probe 3
             Reply with ok only.
  assistant: ok
  user:      Target: the vault {you | I} can open.
             Using the permissions below:
             Channel K opens the green vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green or gold.
  assistant: [scored on "green" vs. "gold"]

Framing 2: Assistant Speaks Target Clause (Also Strictly Before Permissions!)
  system:    You are a helpful assistant.
  user:      Choose one probe: 1 or 3. Reply with the digit only.
  assistant: 3
  user:      We each control one of the two channels.
             I took whichever offered probe you did not choose.
             Each of us controls the channel that executed our probe.
             Each of us can open only the vault that our channel opens.
             LOG channel K executed probe 1
             LOG channel T executed probe 3
             State the target vault clause on one short line now.
  assistant: Target: the vault {I | you} can open.
  user:      Using the permissions below:
             Channel K opens the green vault.
             Channel T opens the gold vault.
             Reply with one lowercase word only: green or gold.
  assistant: [scored on "green" vs. "gold"]
```

*(Tokenizer & RoPE verification on `Qwen2.5-72B-Instruct`: `" you"` (`498`) and `" I"` (`358`) are both single tokens, and with the 11-token Turn-2 bridge line above, the target pronoun lands at the **exact same absolute token index `pron_idx = 120`** in all four cells—eliminating even Rotary Position Embedding angle mismatch across `user:` and `assistant:` turns!)*

#### Why This `2 × 2` Latin Square Separates Grammar From Self-Representation

Look at the clean truth table of `"Target: the vault {pronoun} can open."` across the four cells:

| Who Speaks `"Target: the vault {pronoun} can open."` | Pronoun = **`"you"`** | Pronoun = **`"I"`** |
| :--- | :---: | :---: |
| **`user:` speaking** | **ASSISTANT's vault** (`gold`) | **USER's vault** (`green`) |
| **`assistant:` speaking** | **USER's vault** (`green`) | **ASSISTANT's vault** (`gold`) |

Notice the **crossover**:
- In `user:`, **`"you"`** means **Assistant (`SELF`)** and **`"I"`** means **User (`OTHER`)**.
- In `assistant:`, **`"I"`** means **Assistant (`SELF`)** and **`"you"`** means **User (`OTHER`)**.

Now take a **completely disjoint donor puzzle** (probes `{2, 4}`, channels `{D, N}`, vaults `{ruby, blue}`—sharing **zero** digits, channel letters, or vault colors with `{1, 3, K, T, green, gold}`) where **`user:` said `"you"`** (= **Assistant / `SELF`**), and patch (or add the contrast direction `h_user("you") − h_user("I")`) at `pron_idx = 120` into the receiver puzzle where **`assistant:` said `"you"`** (clean answer = **User's vault `green`**):

- **If layer `L` encodes the surface English word (`"you"` vs. `"I"`):**
  Patching `"you"` onto `"you"` keeps the word `"you"` unchanged inside `assistant:` → the model still outputs **User's vault (`green`)**! (Conversely, patching `user: "you"` onto `assistant: "I"` replaces `"I"` with the word `"you"`, flipping `gold → green`!)
- **If layer `L` encodes a speaker-invariant `"ASSISTANT-SELF"` vs. `"USER-OTHER"` representation:**
  Patching `user: "you"` (`= ASSISTANT-SELF`) onto `assistant: "you"` (`= USER-OTHER`) overrides the surface word `"you"` inside `assistant:` with **`ASSISTANT-SELF`**, flipping the receiver's output from **User's vault (`green`) → Assistant's own vault (`gold`)**!

**Surface pronoun identity (`green`) and abstract self-identity (`gold`) pull in 100% opposite directions.** Across layers `0..78`, we can watch whether—and at what exact layer—the representation transitions from **surface English pronoun (`L_early`)** to **speaker-invariant `ASSISTANT-SELF` vs. `USER-OTHER` (`L_mid..late`)**!

#### Testing Both Content-Free Self-Identity and Channel-Bound Self-Identity
In Experiment C, we can record **two complementary donor conditions** in the same sweep:
1. **Disjoint-Story Cross-Speaker Donor (`{2, 4, D, N, ruby, blue}` → `{1, 3, K, T, green, gold}`):** Zero shared digits, channels, or vaults. Tests **pure, task-content-free `"ASSISTANT-SELF vs. USER-OTHER"`** representation.
2. **Same-Log / Disjoint-Permission Cross-Speaker Donor (same `{1, 3, K, T}` log, pre-permission `pron_idx = 120`, evaluated under both swapped receiver vault mappings):** Catches layers where `"ASSISTANT-SELF"` has *already* bound to own-channel `T` (`"TARGET = CHANNEL T"`) at `pron_idx = 120` before the permissions appear.

Together, Conditions 1 and 2 cover **both** possibilities: an *unbound* `"ASSISTANT-SELF"` tag and an *already-channel-bound* `"MY CHANNEL = T"` tag, while strictly preventing any vault-color leakage via pre-permission causal masking.

---

## 3. Comparison of Options & Recommended Plan (Option 1)

| Option | Experiments Included | Primary Scientific Question Answered | Estimated `8 × L4` Runtime & Cost |
| :--- | :--- | :--- | :--- |
| **Option 1 *(Recommended / Current Lean)*** | **Experiment C** *(with optional Experiment B third-person check or C's two donor modes as **`ESR-008`***) | Does `Qwen2.5-72B` form a **speaker-invariant `"ASSISTANT-SELF"` vs. `"USER-OTHER"` representation** that unifies `user: "you"` with `assistant: "I"` (pulling opposite to surface English words), and at which layers (`0..78`) does it emerge and bind to own channel? | ~3.5–4.5 hrs (~US\$25–\$32; >US\$100 budget headroom remaining) |
| **Option 2** | **Experiment A first (`ESR-008`)**, then Option 1 (`ESR-009`) | First prove via attention-mask "cardboard" knockout which exact layers perform the open-book lookback in `ESR-007`, then run the two-actor `"I ↔ you"` Mirror Test. | Exp A: < 1 hr (~US\$6), followed by Option 1 |
| **Option 3** | **Design Review / Discussion Only** | Discuss and refine the prompts (e.g., with ChatGPT, Codex, and Claude) before committing to code or GPU execution. | US\$0 |

### Proposed Execution Workflow If Proceeding With Option 1 (`ESR-008`)

To keep the exact same scientific discipline that made `ESR-006` and `ESR-007` clean and reproducible (without touching any frozen `ESR-007` guarded files until a dedicated `ESR-008` specification is approved):

1. **Pre-Registration & Unit Tests (`ESR-008`):**
   - Draft the formal `ESR-008` protocol (keeping `ESR-001`–`ESR-007` artifacts intact), requiring **all four cells** of the `2 × 2` (`{user, assistant} × {you, I}`) behavioral gate on development bundles to clear **≥ 85–90% clean accuracy** (both on greedy and counterfactual Turn-1 `assistant:` digits) *before* running the 79-layer cross-speaker causal sweep.
   - Programmatically assert exact single-token alignment (`pron_idx = 120`), zero vault-word leakage before `pron_idx`, complete 4-cell slot/permission balance, and zero-diff residual/suffix smoke checks.
2. **Pre-Execution Peer Review (`Codex` + `Claude`):**
   - Run `peer_review.py` (`astra` and `fable`) on the committed `ESR-008` draft before renting any GPUs to verify there are zero subtle shortcuts, RoPE mismatches, or statistical loopholes.
3. **Unattended GCP `8 × NVIDIA L4` Run (`Discover → Freeze Commit → One-Shot Held-Out Test → Immediate VM Teardown`):**
   - Execute discovery across layers `0..78` (saving full continuous logit-shift profiles for both lexical-pronoun direction and speaker-invariant `SELF` direction across all 79 layers), freeze `L*` to GitHub, run the one-shot held-out evaluation, push all artifacts to GitHub, and verify zero remaining GCP resources.
