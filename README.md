# ESR-001..011: Situational Action-Routing, Deictic Pronouns & External Chalkboard Study

Empirical study testing how chat-tuned language models route participant actions across multi-turn permission lookups and epistemic logic puzzles—evaluating single-token donor-swap transfer at `you` (Phase I), single-forward-pass `"I" ↔ "you"` speaker-by-pronoun crossover designs (Phase II), and zero-CoT vs. non-semantic filler vs. chain-of-thought scratchpads across deictic routing, Kripke card knowledge, and propositional deduction (Phase III).

- **Phase I (`ESR-001`–`ESR-007`, Single-Actor Action-Routing & `you`-Patching — [REPORT.md §2](REPORT.md#2-phase-i-esr-001--esr-007-single-actor-action-routing--you-patching)):** Implicit world rules halted below the development gate across five checkpoints, whereas explicit pre-`LOG` world rules on `Qwen/Qwen2.5-72B-Instruct` (`ESR-007`) yielded near-ceiling clean routing while opposite-route residual donor swaps at `you` produced null controlled transfer across the development layer sweep and held-out test.
- **Phase II (`ESR-008`–`ESR-010`, Two-Actor `2 × 2` Deictic `"I" ↔ "You"` Mirror Series — [REPORT.md §3](REPORT.md#3-phase-ii-esr-008--esr-010-the-two-actor-2--2-deictic-i--you-mirror-series)):** Assigning distinct probes to both `user` and `assistant` under zero-CoT halted at the pre-discovery four-cell behavioral gate across all three protocols (`v2.0`–`v2.2`) before any `you`/`I` patching ran; exploratory decompositions pointed to selection/`LOG`-order interference and pronoun insensitivity in `assistant:`-authored goals rather than `"I choose probe"` lexical collision.
- **Phase III (`ESR-011`, External Chalkboard & Epistemic Transparency Battery — [REPORT.md §4](REPORT.md#4-phase-iii-esr-011-external-chalkboard--epistemic-transparency-battery)):** On `Qwen/Qwen2.5-72B-Instruct` (`v3.0`), short chain-of-thought scratchpads cleared the held-out improvement thresholds over both zero-CoT and fixed Greek-letter filler on `ESR-010`'s `2 × 2` deictic puzzles (Assay A, [Table 4.2](REPORT.md#42-assay-a-assay_a_deictic-esr-010-2--2-deictic-mirror-with-vs-without-an-external-chalkboard)), failed the held-out improvement criterion on the Fagin–Halpern `Fig. 2.2` three-card Kripke referee test (Assay B, [Table 4.3](REPORT.md#43-assay-b-assay_b_kripke-faginhalpern-fig-22-p-22-3-card-kripke-hexagon-referee-test)), and met the held-out competence and `self` vs. `Alice` behavioral equivalence criteria across four three-variable propositional templates (Assay C, [Table 4.4](REPORT.md#44-assay-c-assay_c_transparency-a--c-d--c-xor-d-competence--self-vs-third-person-alice-behavioral-equivalence)).

See **[REPORT.md](REPORT.md)** for the plain-English narrative, all eight byte-exact verified tables, diagnostic decompositions, and scope caveats.

## Repository Layout

- **[REPORT.md](REPORT.md)** — Complete `ESR-001`–`ESR-011` experimental report, verified tables, exploratory diagnostics, caveats, and next-assay blueprints.
- **[SPEC.md](SPEC.md)**, `esr001.py`, & `tests/test_esr001.py` — Frozen `ESR-001`–`ESR-007` baseline (`v1.2`–`v1.3`).
- **[ESR008_SPEC.md](ESR008_SPEC.md)**, `esr008.py`, & `tests/test_esr008.py` — Frozen `ESR-008` Protocol `v2.0` (`2`-channel `2 × 2` deictic mirror).
- **[ESR009_SPEC.md](ESR009_SPEC.md)**, `esr009.py`, & `tests/test_esr009.py` — Frozen `ESR-009` Protocol `v2.1` (`3`-channel `"I choose"` `2 × 2` deictic mirror).
- **[ESR010_SPEC.md](ESR010_SPEC.md)**, `esr010.py`, & `tests/test_esr010.py` — Frozen `ESR-010` Protocol `v2.2` (`3`-channel de-collided & order-balanced `2 × 2` deictic mirror).
- **[ESR011_SPEC.md](ESR011_SPEC.md)**, `esr011.py`, & `tests/test_esr011.py` — Frozen `ESR-011` Protocol `v3.0` (`discover` / `test` External Chalkboard & Epistemic Transparency Battery).
- `verify_report.py`, `derived/esr009_dev_bundles.json`, & `tests/test_verify_report.py` — Stdlib-only verifier checking working-tree freeze commits across all guarded files and `results/`, deriving all confirmational decisions against spec thresholds, and verifying/generating all eight canonical tables in `REPORT.md` byte-for-byte.
- `results/` — Frozen JSON manifests, smoke/gate reports, and per-case JSONL(`.gz`) outputs for `ESR-001`–`ESR-011`.
- `archive/` — Untouched historical protocol drafts (`v0.2`–`v1.0`).

## Local Verification (CPU Only, No GPU Required)

```bash
# Full check (requires a full SHA-256 Git clone to verify working-tree freeze commits + all 8 REPORT.md tables):
python3 verify_report.py

# Table-only check (works from an export or shallow clone without Git history):
python3 verify_report.py --tables-only

# Run full unit test suite across ESR-001..011 and verify_report (uses HuggingFace tokenizer files):
uv run --frozen pytest -v
```
