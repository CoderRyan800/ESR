# ESR-001..009: Minimal Situational Self-Modeling Study

Empirical study testing whether chat-tuned language models track self- and other-referential actions across multi-turn permission lookups, and whether deictic pronouns (`"you"` / `"I"`) act as transferable causal bottlenecks before the permission table appears.

- **`ESR-001`–`ESR-005` (Protocol v1.2, Implicit Rules, 90% Gate):** Five checkpoints across three sizes (`7B`, `32B`, `72B`) and three families halted cleanly at the 90% development gate (`55.25%`–`83.75%`).
- **`ESR-006` & `ESR-007` (`Qwen/Qwen2.5-72B-Instruct`, Single-Actor `you`-Patching, 80% Gate):** Explicit pre-`LOG` world rules jumped held-out clean accuracy from `86.19%` (`ESR-006`, Protocol v1.2) to **`99.19%` (`1,587/1,600`)** (`ESR-007`, Protocol v1.3), while single-token patching at `you` yielded `0/400` controlled successes at every candidate layer (`0..78`) on dev and `0/1,600` (`ESR-007`) at tie-broken `L* = 0` on held-out.
- **`ESR-008` (`Qwen/Qwen2.5-72B-Instruct`, Protocol v2.0 `2 × 2` Deictic Mirror Test):** Halted cleanly at the 4-cell 90% behavioral gate (`54.69%` overall; `user_you = 91.67%`, `asst_I = 85.42%`, `user_I = 31.25%`, `asst_you = 10.42%`; `0/48` bundles all-4-clean) under implicit complement user probes and `user:`-voiced `"You/I"` rules.
- **`ESR-009` (`Qwen/Qwen2.5-72B-Instruct`, Protocol v2.1 Symmetrized 3-Channel `2 × 2` Deictic Mirror Test):** Eliminates complement negation and pre-target `"You/I"` rule anchoring via neutral third-person `system:` rules, symmetric Turn-1 `"I choose probe <digit>."` choices across a 3-channel `LOG`, and an explicitly addressed goal line.

## Repository Layout

- **[REPORT.md](REPORT.md)** — Plain-English narrative, complete `ESR-001`–`ESR-007` results tables, exploratory 79-layer logit-shift diagnostics, caveats, and untested routing hypotheses.
- **[NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md)** — Peer-reviewed next-phase experimental roadmap (`Design 1` attention-mask knockout, `Design 2` third-person referee switch, and `Design 3` `2 × 2` deictic `"I" ↔ "you"` Pronoun Mirror Test).
- **[ESR009_SPEC.md](ESR009_SPEC.md)** & `esr009.py` / `tests/test_esr009.py` — Standalone pre-registered `ESR-009` specification, runner, and unit tests for Protocol v2.1.
- **[ESR008_SPEC.md](ESR008_SPEC.md)** & `esr008.py` / `tests/test_esr008.py` — Frozen `ESR-008` Protocol v2.0 specification, runner, unit tests, and `results/esr008_qwen25_72b_deictic_mirror/` gate records.
- **[SPEC.md](SPEC.md)**, `esr001.py`, & `tests/test_esr001.py` — Frozen `ESR-007` Protocol v1.3 baseline (verified at zero diff by `verify_report.py`).
- `verify_report.py` — Stdlib-only verification script recomputing `REPORT.md` table counts, margins, bundle-level standard errors, and asserting zero diff on `ESR-007` guarded files against freeze commit `b58d1fb0`.
- `results/` — Committed JSON manifests, smoke/gate reports, and per-case JSONL outputs for `ESR-001`–`ESR-009`.
- `archive/` — Untouched historical protocol baselines (`v0.2`–`v1.0`).

## Local Verification (No GPU Required)

```bash
# Recompute report counts/margins from results/ and verify frozen ESR-007 guarded files:
python3 verify_report.py

# Run full unit test suite across ESR-001..009:
uv run --frozen pytest -v
```
