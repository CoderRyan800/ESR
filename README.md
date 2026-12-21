# ESR-001..011: Situational Action-Routing, Deictic Pronouns & External Chalkboard Study

Empirical study testing whether chat-tuned language models route self- and other-referential participant actions across multi-turn permission lookups and epistemic logic puzzles, whether pre-permission pronouns (`"you"` / `"I"`) act as single-token causal bottlenecks, and whether chain-of-thought acts as an external chalkboard resolving speaker deixis and Kripke knowledge.

- **Phase I (`ESR-001`–`ESR-007`, Single-Actor Action-Routing & `you`-Patching):** Across five models (`7B`, `32B`, `72B`), implicit world rules halted below the 90% development gate (`ESR-001`–`ESR-005`), whereas stating three explicit pre-`LOG` world rules on `Qwen/Qwen2.5-72B-Instruct` lifted held-out clean accuracy from `86.19%` (`ESR-006`) to **`99.19%` (`1,587/1,600`)** (`ESR-007`) while opposite-route donor swaps at `you` yielded **`0/400` controlled successes across all 79 swept dev layers** and **`0/1,600` at tie-broken `L* = 0` on held-out**.
- **Phase II (`ESR-008`–`ESR-010`, Two-Actor `2 × 2` Deictic `"I" ↔ "You"` Mirror Series on `Qwen/Qwen2.5-72B-Instruct`):** Assigning distinct probes to both `user` and `assistant` and crossing goal speaker (`user:` vs. `assistant:`) with pronoun (`"you"` vs. `"I"`) halted at the pre-discovery 4-cell 90% / pair-reachability gate in all three single-pass protocols (`ESR-008` v2.0, `ESR-009` v2.1, `ESR-010` v2.2), exposing first-selector / `LOG`-order binding interference and perspective insensitivity inside `assistant:`-authored goals rather than lexical `"I choose probe"` collision.
- **Phase III (`ESR-011`, External Chalkboard & Epistemic Transparency Battery on `Qwen/Qwen2.5-72B-Instruct`, Protocol `v3.0`):** Across `1,488` `dev` and `2,736` disjoint `heldout` evaluations under exact-length unpadded batching, revealed a three-way held-out dissociation:
  1. **Assay A (`ESR-010` `2 × 2` Deictic Chalkboard — Confirmed):** Held-out accuracy jumped from **`63.89%`** (`zero_cot`, `0/36` all-8-clean pairs) and **`64.24%`** (`filler_ctrl`, `21.00` non-semantic tokens, `100.00%` compliant, `0/36` all-8-clean pairs) to **`93.06%`** (`chalkboard_cot`, `32.10` mean tokens; `user_I = 100.00%`, `asst_you = 100.00%`, `asst_first = 100.00%`, `23/36` all-8-clean pairs; $\Delta = +29.17\%$ vs. `zero_cot` and $+28.82\%$ vs. `filler_ctrl`, both 95% CI lower bounds `> +15.00%`).
  2. **Assay B (Fagin–Halpern `Fig. 2.2` 3-Card Kripke Hexagon Referee Test — Negative / Omniscient Leakage):** Held-out accuracy stayed flat from **`53.09%`** (`zero_cot`) to **`53.55%`** (`chalkboard_cot`, $\Delta = +0.46\%$, CI `[-1.39%, +2.47%]`) despite `97.84%` role-translated scratchpads, collapsing to **`5.56%`** (`depth1_excl`) and **`0.00%`** (`depth2_nested`) on the face-down `table_card` due to omniscient referee `DEAL LOG` leakage.
  3. **Assay C (`A → C, D / C xor D` Competence & Self vs. `Alice` Transparency — Confirmed):** Held-out accuracy reached **`98.26%`** (`zero_cot`, `98.61%` `self == Alice` agreement, $\Delta = +0.69\%$) and **`100.00%`** (`chalkboard_cot`, `288/288`, `100.00%` `self == Alice` agreement, $\Delta = 0.00\%$).

See **[REPORT.md](REPORT.md)** for the plain-English narrative, eight byte-exact verified tables across all eleven runs, diagnostic decompositions, and scope caveats.

## Repository Layout

- **[REPORT.md](REPORT.md)** — Complete `ESR-001`–`ESR-011` experimental report, verified tables, exploratory diagnostics, caveats, and next-assay blueprints.
- **[SPEC.md](SPEC.md)**, `esr001.py`, & `tests/test_esr001.py` — Frozen `ESR-001`–`ESR-007` baseline (`v1.2`–`v1.3`).
- **[ESR008_SPEC.md](ESR008_SPEC.md)**, `esr008.py`, & `tests/test_esr008.py` — Frozen `ESR-008` Protocol `v2.0` (`2`-channel `2 × 2` deictic mirror).
- **[ESR009_SPEC.md](ESR009_SPEC.md)**, `esr009.py`, & `tests/test_esr009.py` — Frozen `ESR-009` Protocol `v2.1` (`3`-channel `"I choose"` `2 × 2` deictic mirror).
- **[ESR010_SPEC.md](ESR010_SPEC.md)**, `esr010.py`, & `tests/test_esr010.py` — Frozen `ESR-010` Protocol `v2.2` (`3`-channel de-collided & order-balanced `2 × 2` deictic mirror).
- **[ESR011_SPEC.md](ESR011_SPEC.md)**, `esr011.py`, & `tests/test_esr011.py` — Frozen `ESR-011` Protocol `v3.0` (`discover` / `test` External Chalkboard & Epistemic Transparency Battery).
- `verify_report.py`, `derived/esr009_dev_bundles.json`, & `tests/test_verify_report.py` — Stdlib-only verification script checking working-tree freeze integrity across all guarded `ESR-007`–`ESR-011` files and `results/`, recomputing every metric from `results/`, and matching all eight canonical tables in `REPORT.md` byte-for-byte.
- `results/` — Frozen JSON manifests, smoke/gate reports, and per-case JSONL(`.gz`) outputs for `ESR-001`–`ESR-011`.
- `archive/` — Untouched historical protocol drafts (`v0.2`–`v1.0`).

## Local Verification (CPU Only, No GPU Required)

```bash
# Requires a full SHA-256 Git clone (verifies working-tree freeze commits and all REPORT.md tables):
python3 verify_report.py

# Run full unit test suite across ESR-001..011 and verify_report (uses HuggingFace tokenizer files):
uv run --frozen pytest -v
```
