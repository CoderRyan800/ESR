# ESR-001..010: Minimal Situational Self-Modeling Study

Empirical study testing whether chat-tuned language models track self- and other-referential actions across multi-turn permission lookups, and whether deictic pronouns (`"you"` / `"I"`) act as transferable causal bottlenecks before the permission table appears.

- **`ESR-001`–`ESR-005` (Protocol v1.2, Implicit Rules, 90% Gate):** Five checkpoints across three sizes (`7B`, `32B`, `72B`) and three families halted cleanly at the 90% development gate (`55.25%`–`83.75%`).
- **`ESR-006` & `ESR-007` (`Qwen/Qwen2.5-72B-Instruct`, Single-Actor `you`-Patching, 80% Gate):** Explicit pre-`LOG` world rules jumped held-out clean accuracy from `86.19%` (`ESR-006`, Protocol v1.2) to **`99.19%` (`1,587/1,600`)** (`ESR-007`, Protocol v1.3), while single-token patching at `you` yielded `0/400` controlled successes at every candidate layer (`0..78`) on dev and `0/1,600` (`ESR-007`) at tie-broken `L* = 0` on held-out.
- **`ESR-008` (`Qwen/Qwen2.5-72B-Instruct`, Protocol v2.0 `2 × 2` Deictic Mirror Test):** Halted cleanly at the 4-cell 90% behavioral gate (`54.69%` overall; `user_you = 91.67%`, `asst_I = 85.42%`, `user_I = 31.25%`, `asst_you = 10.42%`; `0/48` bundles all-4-clean) under implicit complement user probes and `user:`-voiced `"You/I"` rules.
- **`ESR-009` (`Qwen/Qwen2.5-72B-Instruct`, Protocol v2.1 Symmetrized 3-Channel `2 × 2` Deictic Mirror Test):** Neutral third-person `system:` rules and explicit 3-channel `"I choose probe <digit>."` Turn-1 replies cured both User-referent cells (`user_I = 98.61%`, `asst_you = 90.28%`, `99.31%` rejection of the 3rd unassigned vault; `19/72` bundles all-4-clean), while halting at the gate on reversed-`LOG` interference across Assistant-referent cells (`user_you = 50.00%`, `asst_I = 36.11%`).
- **`ESR-010` (`Qwen/Qwen2.5-72B-Instruct`, Protocol v2.2 Turn-1 De-Collided & Order-Balanced `2 × 2` Deictic Mirror Test):** Eliminating `"I choose probe"` lexical collision and all pre-target `"I"`/`"you"` tokens under `50/50` selection-order counterbalancing preserved `97.22%` rejection of the 3rd unassigned vault (`8/288` unused-probe errors) and lifted Assistant-referent cells (`user_you = 69.44%`, `asst_I = 62.50%`; `user_I = 84.72%`), while halting cleanly at the gate on `asst_you = 44.44%` (`65.28%` overall; `6/72` bundles all-4-clean) due to order-crossed positional interference (`0/36` all-4-clean) and `Framing 2` pronoun insensitivity (`63/72 = 87.50%` identical vault prediction across `asst_I` vs. `asst_you`).

## Repository Layout

- **[REPORT.md](REPORT.md)** — Plain-English narrative, complete `ESR-001`–`ESR-010` results tables (Phase I single-actor `you`-patching and Phase II `2 × 2` deictic pronoun mirror series), order-regime and within-bundle diagnostic decompositions, and caveats.
- **[NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md)** — Peer-reviewed next-phase experimental roadmap (`Design 1` attention-mask knockout, `Design 2` third-person referee switch, and `Design 3` `2 × 2` deictic `"I" ↔ "you"` Pronoun Mirror Test).
- **[ESR010_SPEC.md](ESR010_SPEC.md)** & `esr010.py` / `tests/test_esr010.py` — Frozen `ESR-010` Protocol v2.2 specification, runner, unit tests, and `results/esr010_qwen25_72b_decollided_deictic/` gate records.
- **[ESR009_SPEC.md](ESR009_SPEC.md)** & `esr009.py` / `tests/test_esr009.py` — Frozen `ESR-009` Protocol v2.1 specification, runner, unit tests, and `results/esr009_qwen25_72b_sym_deictic/` gate records.
- **[ESR008_SPEC.md](ESR008_SPEC.md)** & `esr008.py` / `tests/test_esr008.py` — Frozen `ESR-008` Protocol v2.0 specification, runner, unit tests, and `results/esr008_qwen25_72b_deictic_mirror/` gate records.
- **[SPEC.md](SPEC.md)**, `esr001.py`, & `tests/test_esr001.py` — Frozen `ESR-007` Protocol v1.3 baseline (verified at zero diff by `verify_report.py`).
- `verify_report.py` — Stdlib-only verification script recomputing `REPORT.md` table counts, margins, bundle-level standard errors, and `ESR-008`–`ESR-010` decompositions from `results/`, while asserting zero diff on all frozen `ESR-007`–`ESR-010` guarded files and `results/`.
- `results/` — Committed JSON manifests, smoke/gate reports, and per-case JSONL outputs for `ESR-001`–`ESR-010`.
- `archive/` — Untouched historical protocol baselines (`v0.2`–`v1.0`).

## Local Verification (No GPU Required)

```bash
# Recompute report counts/margins from results/ and verify frozen ESR-007 guarded files:
python3 verify_report.py

# Run full unit test suite across ESR-001..010 (uses HuggingFace tokenizer files):
uv run --frozen pytest -v
```
