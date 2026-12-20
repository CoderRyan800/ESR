# ESR-001..007: Minimal Situational Self-Modeling Pilot

Empirical study testing whether chat-tuned language models track the digit recorded in an earlier `assistant:` turn across a two-hop permission lookup, and whether the self-referential pronoun `you` acts as a single-token causal bottleneck before the permission table appears.

Five checkpoints across three parameter sizes (`7B`, `32B`, `72B`) and three model families were screened at the behavioral gate under implicit world rules (`ESR-001`–`ESR-005`, all halting at the 90% development gate). Single-site residual-stream patching at `you` ran on `Qwen/Qwen2.5-72B-Instruct` under an 80% gate with implicit rules (`ESR-006`, Protocol v1.2: `86.19%` held-out clean accuracy) and explicit pre-`LOG` rules (`ESR-007`, Protocol v1.3: `99.19%` held-out clean accuracy, `1,587/1,600`). In both `ESR-006` and `ESR-007`, patching `you` produced `0/400` controlled successes at every candidate layer (`0..78`) on the exploratory development sweep, and `1/1,600` (`ESR-006`) vs. `0/1,600` (`ESR-007`) at tie-broken `L* = 0` (the sole layer evaluated on held-out cases).

## Repository Layout

- **[REPORT.md](REPORT.md)** — Plain-English narrative, complete `ESR-001`–`ESR-007` results tables, exploratory 79-layer logit-shift diagnostics, caveats, and untested routing hypotheses.
- **[NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md)** — Peer-reviewed next-phase experimental roadmap (`Design 1` attention-mask knockout, `Design 2` third-person referee switch, and `Design 3` `2 × 2` deictic `"I" ↔ "you"` Pronoun Mirror Test for `ESR-008`).
- **[ESR008_SPEC.md](ESR008_SPEC.md)** & `esr008.py` / `tests/test_esr008.py` — Standalone pre-registered `ESR-008` specification, runner, and unit tests for the `2 × 2` Deictic Pronoun Mirror Test (leaving all `ESR-007` guarded files untouched).
- **[SPEC.md](SPEC.md)** — Frozen Protocol v1.3 specification (`ESR-007`, building on `ESR-001`–`ESR-006`).
- `esr001.py` — Single-file dataset builder, tokenizer verifier, activation-patching runner, freeze guard, and bootstrap analyzer.
- `tests/test_esr001.py` — Unit test suite (500-bundle tokenization, 4-cell balance, sibling donor symmetry, hook/suffix equivalence, and SHA-256 freeze guards).
- `verify_report.py` — Stdlib-only verification script recomputing `REPORT.md` table counts, margins, bundle-level standard errors, and checking that guarded files have zero diff against `ESR-007` freeze commit `b58d1fb0`.
- `results/` — Committed JSON manifests, smoke/gate reports, and per-case JSONL outputs for `ESR-001`–`ESR-007`.
- `archive/` — Untouched historical protocol baselines (`v0.2`–`v1.0`).

## Local Verification (No GPU Required)

```bash
# Recompute report counts/margins from results/ and verify frozen guarded files:
python3 verify_report.py

# Run full unit test suite (downloads pinned Qwen2.5 and Olmo-3.1 tokenizers on first run):
uv run --frozen pytest -v
```

*(Note: Running `esr001.py discover` or `esr001.py test` at `HEAD` intentionally refuses to overwrite completed `ESR-007` artifacts; to reproduce the `8 × NVIDIA L4` GPU run from scratch, check out pre-discovery SHA-256 commit `4d71d213ff05d820db5449c55aaaab41044e395edb7ff5b227379a8d35072c33`.)*
