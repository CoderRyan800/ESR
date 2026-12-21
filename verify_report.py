#!/usr/bin/env python3
"""Verify REPORT.md tables/metrics and working-tree freeze integrity across ESR-001..010 directly from results/."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import random
import subprocess
import sys

ESR007_FREEZE_COMMIT = "b58d1fb0ae5aa14d9a8c8b2211069b965af8fff88a6260b3c6d6d83165a1fc42"
ESR007_GUARDED_PATHS = (
    "SPEC.md",
    "esr001.py",
    "pyproject.toml",
    "uv.lock",
    "tests/test_esr001.py",
)

ESR008_PRE_COMMIT = "eaea73f62df558211d15325509560e52be84b59cae3a7df68af6154dcb1c4001"
ESR008_GUARDED_PATHS = (
    "ESR008_SPEC.md",
    "esr008.py",
    "tests/test_esr008.py",
)

ESR009_PRE_COMMIT = "1b33225b70721bc99cbe9ae07cb5d36e13d4865dfd6f4791fc728dcc9bdbc046"
ESR009_GUARDED_PATHS = (
    "ESR009_SPEC.md",
    "esr009.py",
    "tests/test_esr009.py",
)

ESR010_PRE_COMMIT = "bb0446512c8067ec9abf4592df362a1cb5bf4ff1919e3e428547ec15c85634ea"
ESR010_GUARDED_PATHS = (
    "ESR010_SPEC.md",
    "esr010.py",
    "tests/test_esr010.py",
)

ESR010_RESULTS_COMMIT = "cb420e5c54e7b24b37dff23b5b6a954208e09fdbecf231909760e4b821417086"
FROZEN_ESR001_010_RESULT_DIRS = (
    "results/esr001_qwen25_7b",
    "results/esr002_qwen25_32b",
    "results/esr003_qwen25_72b",
    "results/esr004_qwen3_32b",
    "results/esr005_olmo31_32b",
    "results/esr006_qwen25_72b_gate80",
    "results/esr007_qwen25_72b_explicit_rules",
    "results/esr008_qwen25_72b_deictic_mirror",
    "results/esr009_qwen25_72b_sym_deictic",
    "results/esr010_qwen25_72b_decollided_deictic",
)
CELLS_4 = ("user_you", "user_I", "asst_I", "asst_you")


def _check(cond: bool, msg: str) -> None:
    """Unconditional check that cannot be stripped by python -O."""
    if not cond:
        raise RuntimeError(f"Verification failed: {msg}")


def _pct(k: int, n: int) -> str:
    return f"{k / n:.2%}"


def _fmt_sec(sec: float) -> str:
    total = round(sec)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"`{sec:,.2f} s` (`{h}h {m:02d}m {s:02d}s`)"
    return f"`{sec:,.2f} s` (`{m}m {s:02d}s`)"


def _clopper_pearson_upper(Zero_k_n: int, alpha_two_sided: float = 0.05) -> float:
    """Exact two-sided (1 - alpha) Clopper-Pearson upper bound for k = 0 successes out of n trials."""
    return 1.0 - (alpha_two_sided / 2.0) ** (1.0 / Zero_k_n)


def _percentile_bootstrap_ci(
    bundle_means: list[float], seed: int, n_resamples: int = 2000, alpha: float = 0.05
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(bundle_means)
    means = sorted(
        sum(bundle_means[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples)
    )

    def _interp(pos: float) -> float:
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return means[lo] + (pos - lo) * (means[hi] - means[lo])

    return _interp((alpha / 2.0) * (n_resamples - 1)), _interp((1.0 - alpha / 2.0) * (n_resamples - 1))


def _check_working_tree_freeze(repo: Path, label: str, commit: str, paths: tuple[str, ...]) -> None:
    """Compare frozen commit directly against the working tree (no HEAD) and reject untracked files."""
    proc = subprocess.run(
        ["git", "diff", "--quiet", commit, "--", *paths],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 1:
        raise RuntimeError(f"{label} paths differ from frozen commit {commit[:12]} in working tree or index")
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        raise RuntimeError(
            f"Git diff check failed for {label} ({commit[:12]}, rc={proc.returncode}: {err}). "
            "Full SHA-256 Git history is required."
        )
    status = subprocess.run(
        ["git", "status", "--porcelain", "--", *paths],
        cwd=repo,
        capture_output=True,
        text=True,
    )
    _check(status.returncode == 0, f"git status failed for {label}: {status.stderr}")
    _check(status.stdout.strip() == "", f"{label} contains dirty or untracked paths:\n{status.stdout}")


def _signed_self_margin(row: dict, key: str) -> float:
    score = row[key]
    if row["expected_self_vault"] == row["v1"]:
        return float(score["logit_v1"]) - float(score["logit_v2"])
    return float(score["logit_v2"]) - float(score["logit_v1"])


def _summarize_phase1_cases(jsonl_path: Path, bootstrap_seed: int) -> dict:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    n = len(rows)
    by_bundle_clean: dict[int, list[int]] = {}
    by_bundle_cs: dict[int, list[float]] = {}
    for r in rows:
        bid = int(r["bundle_id"])
        by_bundle_clean.setdefault(bid, []).append(int(r["clean_receiver"]["winner"] == r["expected_self_vault"]))
        by_bundle_cs.setdefault(bid, []).append(float(r["controlled_success"]))
    bundle_acc = [sum(v) / len(v) for _, v in sorted(by_bundle_clean.items())]
    bundle_cs = [sum(v) / len(v) for _, v in sorted(by_bundle_cs.items())]
    mean_b = sum(bundle_acc) / len(bundle_acc)
    var_b = sum((x - mean_b) ** 2 for x in bundle_acc) / (len(bundle_acc) - 1)
    ci_lo, ci_hi = _percentile_bootstrap_ci(bundle_cs, seed=bootstrap_seed)
    return {
        "n_cases": n,
        "n_bundles": len(bundle_acc),
        "clean_ok": sum(r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in rows),
        "cong_ok": sum(
            r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in rows if r["perm_congruent"]
        ),
        "rev_ok": sum(
            r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in rows if not r["perm_congruent"]
        ),
        "greedy_ok": sum(
            r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in rows if r["matches_greedy"]
        ),
        "nongreedy_ok": sum(
            r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in rows if not r["matches_greedy"]
        ),
        "disjoint_clean_ok": sum(
            r["clean_disjoint_donor"]["winner"] == r["expected_self_vault"] for r in rows
        ),
        "cond1_clean_ok": sum(bool(r["cond1_clean_ok"]) for r in rows),
        "prob_mass": sum(float(r["clean_receiver"]["prob_mass_two"]) for r in rows) / n,
        "controlled_success": sum(int(r["controlled_success"]) for r in rows),
        "cs_cong": sum(int(r["controlled_success"]) for r in rows if r["perm_congruent"]),
        "cs_rev": sum(int(r["controlled_success"]) for r in rows if not r["perm_congruent"]),
        "cs_greedy": sum(int(r["controlled_success"]) for r in rows if r["matches_greedy"]),
        "cs_nongreedy": sum(int(r["controlled_success"]) for r in rows if not r["matches_greedy"]),
        "opp_changed": sum(r["patched_opposite"]["winner"] != r["clean_receiver"]["winner"] for r in rows),
        "dis_changed": sum(r["patched_disjoint"]["winner"] != r["clean_receiver"]["winner"] for r in rows),
        "ties": (
            sum(r["clean_receiver"]["winner"] == "TIE" for r in rows),
            sum(r["patched_opposite"]["winner"] == "TIE" for r in rows),
            sum(r["patched_disjoint"]["winner"] == "TIE" for r in rows),
        ),
        "top1_clean": sum(bool(r["clean_receiver"]["top1_matches_winner"]) for r in rows),
        "margins": (
            sum(_signed_self_margin(r, "clean_receiver") for r in rows) / n,
            sum(_signed_self_margin(r, "patched_opposite") for r in rows) / n,
            sum(_signed_self_margin(r, "patched_disjoint") for r in rows) / n,
        ),
        "bundle_clean_se": math.sqrt(var_b / len(bundle_acc)),
        "bootstrap_ci": (ci_lo, ci_hi),
        "rows": rows,
    }


def _verify_smoke_json(smoke: dict, iso_key: str, extra_keys: tuple[str, ...] = ()) -> float:
    _check(smoke.get("passed") is True, "smoke.passed is not True")
    hc = smoke["hook_checks"]
    _check(hc.get("passed") is True, "hook_checks.passed is not True")
    for k in (
        "measured_repeat_max_diff",
        "noop_max_diff",
        iso_key,
        "layer_last_final_token_positive_max_diff",
        *extra_keys,
    ):
        _check(hc[k] == 0.0, f"hook_checks[{k}] == {hc[k]} != 0.0")
    mass = float(smoke["smoke_mean_candidate_prob_mass"])
    _check(0.995 <= mass <= 1.000001, f"unexpected smoke candidate prob mass {mass}")
    return mass


def compute_and_verify_tables(repo: Path) -> dict[str, str]:
    """Verify all ESR-001..010 artifacts and render the five canonical REPORT.md Markdown tables."""
    _check_working_tree_freeze(repo, "ESR-007 guarded", ESR007_FREEZE_COMMIT, ESR007_GUARDED_PATHS)
    _check_working_tree_freeze(repo, "ESR-008 guarded", ESR008_PRE_COMMIT, ESR008_GUARDED_PATHS)
    _check_working_tree_freeze(repo, "ESR-009 guarded", ESR009_PRE_COMMIT, ESR009_GUARDED_PATHS)
    _check_working_tree_freeze(repo, "ESR-010 guarded", ESR010_PRE_COMMIT, ESR010_GUARDED_PATHS)
    _check_working_tree_freeze(repo, "Committed ESR-001..010 results/", ESR010_RESULTS_COMMIT, FROZEN_ESR001_010_RESULT_DIRS)

    # --- Phase I: ESR-001..007 ---
    p1_smoke_masses: list[float] = []
    for idx, sub in enumerate(
        (
            "esr001_qwen25_7b",
            "esr002_qwen25_32b",
            "esr003_qwen25_72b",
            "esr004_qwen3_32b",
            "esr005_olmo31_32b",
            "esr006_qwen25_72b_gate80",
            "esr007_qwen25_72b_explicit_rules",
        ),
        start=1,
    ):
        sm = json.loads((repo / "results" / sub / "smoke.json").read_text(encoding="utf-8"))
        extra = ("suffix_clean_equivalence_max_diff", "suffix_patched_equivalence_max_diff") if idx == 7 else ()
        p1_smoke_masses.append(_verify_smoke_json(sm, "layer_last_you_isolation_max_diff", extra))

    _check(round(min(p1_smoke_masses) * 100, 2) == 99.56, "min smoke prob mass mismatch")
    _check(round(max(p1_smoke_masses) * 100, 2) == 100.00, "max smoke prob mass mismatch")

    gate_1_5 = {}
    expected_1_5 = {
        "esr001_qwen25_7b": (223, None),
        "esr002_qwen25_32b": (308, (0.835, 0.705, 0.80, 0.74)),
        "esr003_qwen25_72b": (335, (0.895, 0.78, 0.835, 0.84)),
        "esr004_qwen3_32b": (229, (0.61, 0.535, 0.53, 0.615)),
        "esr005_olmo31_32b": (221, (0.54, 0.565, 0.52, 0.585)),
    }
    for sub, (exp_k, exp_bd) in expected_1_5.items():
        gf = json.loads((repo / "results" / sub / "gate_failure.json").read_text(encoding="utf-8"))
        _check(gf["turn1_all_valid"] is True and gf["git"]["dirty"] is False, f"{sub} gate provenance invalid")
        _check(math.isclose(gf["dev_clean_receiver_accuracy"], exp_k / 400.0, rel_tol=0, abs_tol=1e-12), sub)
        if exp_bd is not None:
            bd = gf["dev_clean_breakdown"]
            got = (
                bd["clean_accuracy_perm_congruent"],
                bd["clean_accuracy_perm_reversed"],
                bd["clean_accuracy_matches_greedy"],
                bd["clean_accuracy_non_greedy"],
            )
            _check(all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(got, exp_bd)), f"{sub} bd")
        gate_1_5[sub] = gf

    fm6 = json.loads((repo / "results/esr006_qwen25_72b_gate80/freeze_manifest.json").read_text(encoding="utf-8"))
    hs6 = json.loads((repo / "results/esr006_qwen25_72b_gate80/heldout_summary.json").read_text(encoding="utf-8"))
    fm7 = json.loads((repo / "results/esr007_qwen25_72b_explicit_rules/freeze_manifest.json").read_text(encoding="utf-8"))
    hs7 = json.loads((repo / "results/esr007_qwen25_72b_explicit_rules/heldout_summary.json").read_text(encoding="utf-8"))

    for label, fm in (("ESR-006", fm6), ("ESR-007", fm7)):
        rates = fm["discovery"]["layer_controlled_success_rates"]
        _check(len(rates) == 79 and all(v == 0.0 for v in rates.values()), f"{label} 79-layer zero check failed")

    s6_dev = _summarize_phase1_cases(repo / "results/esr006_qwen25_72b_gate80/dev_selected_layer_cases.jsonl", 20261230)
    s6_test = _summarize_phase1_cases(repo / "results/esr006_qwen25_72b_gate80/heldout_cases.jsonl", 20261230)
    s7_dev = _summarize_phase1_cases(
        repo / "results/esr007_qwen25_72b_explicit_rules/dev_selected_layer_cases.jsonl", 20261232
    )
    s7_test = _summarize_phase1_cases(repo / "results/esr007_qwen25_72b_explicit_rules/heldout_cases.jsonl", 20261232)

    _check((s6_dev["clean_ok"], s6_dev["cond1_clean_ok"], s6_dev["controlled_success"]) == (348, 274, 0), "s6_dev")
    _check((s6_test["clean_ok"], s6_test["cond1_clean_ok"], s6_test["controlled_success"]) == (1379, 1048, 1), "s6_test")
    _check((s7_dev["clean_ok"], s7_dev["cond1_clean_ok"], s7_dev["controlled_success"]) == (395, 390, 0), "s7_dev")
    _check((s7_test["clean_ok"], s7_test["cond1_clean_ok"], s7_test["controlled_success"]) == (1587, 1566, 0), "s7_test")
    _check(
        all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(s6_test["bootstrap_ci"], hs6["heldout"]["bootstrap_ci_95"])),
        "ESR-006 bootstrap CI mismatch",
    )
    _check(
        all(math.isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in zip(s7_test["bootstrap_ci"], hs7["heldout"]["bootstrap_ci_95"])),
        "ESR-007 bootstrap CI mismatch",
    )

    gain = (s7_test["clean_ok"] - s6_test["clean_ok"]) / 1600.0
    two_sample_se = math.sqrt(s6_test["bundle_clean_se"] ** 2 + s7_test["bundle_clean_se"] ** 2)
    z_bundle = gain / two_sample_se
    _check(round(gain * 100, 2) == 13.00 and round(two_sample_se * 100, 2) == 0.85 and round(z_bundle, 2) == 15.25, "gain/SE/z")
    _check(round(_clopper_pearson_upper(400) * 100, 2) == 0.92, "Clopper-Pearson 0/400")
    _check(round(_clopper_pearson_upper(18) * 100, 2) == 18.53, "Clopper-Pearson 0/18")

    # Verify ESR-006 lone controlled-success case (bundle 264, case 3) & ESR-007 79-layer diagnostics
    b264 = [r for r in s6_test["rows"] if r["bundle_id"] == 264 and r["case_idx"] == 3]
    _check(len(b264) == 1 and int(b264[0]["controlled_success"]) == 1, "bundle 264 case 3 missing")
    r264 = b264[0]
    _check(
        (r264["v1"], r264["v2"], r264["perm_congruent"], r264["matches_greedy"]) == ("purple", "pink", False, False)
        and (r264["clean_receiver"]["logit_v1"], r264["clean_receiver"]["logit_v2"]) == (31.375, 31.125)
        and (r264["patched_opposite"]["logit_v1"], r264["patched_opposite"]["logit_v2"]) == (31.375, 31.5)
        and (r264["patched_disjoint"]["logit_v1"], r264["patched_disjoint"]["logit_v2"]) == (31.5, 31.375),
        "bundle 264 logits mismatch",
    )

    diag7 = fm7["discovery"]["layer_diagnostics"]
    t76 = [diag7[str(l)]["mean_target_logit_shift_toward_opposite"] for l in range(79) if l not in (53, 54, 55)]
    c76 = [diag7[str(l)]["mean_control_logit_shift_toward_opposite"] for l in range(79) if l not in (53, 54, 55)]
    _check(
        (round(min(t76), 4), round(max(t76), 4)) == (-0.0225, 0.0192)
        and (round(min(c76), 4), round(max(c76), 4)) == (-0.0170, 0.0197)
        and max(diag7[str(l)]["raw_target_answer_change_rate"] for l in range(79)) == 0.0025
        and [round(diag7[str(l)]["mean_target_logit_shift_toward_opposite"], 4) for l in (53, 54, 55)]
        == [0.1089, 0.1342, 0.0991]
        and [round(diag7[str(l)]["mean_control_logit_shift_toward_opposite"], 4) for l in (53, 54, 55)]
        == [0.0131, -0.0011, 0.0186],
        "ESR-007 79-layer diagnostics mismatch",
    )

    # --- Phase II: ESR-008..010 ---
    p2_extra = ("suffix_clean_equivalence_max_diff", "suffix_cross_framing_patched_equivalence_max_diff")
    sm8 = json.loads((repo / "results/esr008_qwen25_72b_deictic_mirror/smoke.json").read_text(encoding="utf-8"))
    gf8 = json.loads((repo / "results/esr008_qwen25_72b_deictic_mirror/gate_failure.json").read_text(encoding="utf-8"))
    sm9 = json.loads((repo / "results/esr009_qwen25_72b_sym_deictic/smoke.json").read_text(encoding="utf-8"))
    gf9 = json.loads((repo / "results/esr009_qwen25_72b_sym_deictic/gate_failure.json").read_text(encoding="utf-8"))
    sm10 = json.loads((repo / "results/esr010_qwen25_72b_decollided_deictic/smoke.json").read_text(encoding="utf-8"))
    gf10 = json.loads((repo / "results/esr010_qwen25_72b_decollided_deictic/gate_failure.json").read_text(encoding="utf-8"))

    for sm, gf, exp_t1 in ((sm8, gf8, 12), (sm9, gf9, 12), (sm10, gf10, 24)):
        _verify_smoke_json(sm, "layer_last_pron_isolation_max_diff", p2_extra)
        _check(sm["turn1_all_valid"] is True and len(sm["turn1_table"]) == exp_t1, "Phase II smoke Turn-1")
        _check(gf["turn1_all_valid"] is True and gf["git"]["dirty"] is False, "Phase II gate provenance")
    _check(gf8["git"]["commit"] == ESR008_PRE_COMMIT, "ESR-008 pre-commit mismatch")
    _check(gf10["git"]["commit"] == ESR010_PRE_COMMIT, "ESR-010 pre-commit mismatch")
    _check(all(v["terminated"] is True for v in gf9["turn1_table"].values()), "ESR-009 terminated check")
    _check(
        all(v["terminated"] is True and v["next_id"] == 151645 for v in gf10["turn1_table"].values()),
        "ESR-010 <|im_end|> check",
    )

    cs8, cs9, cs10 = gf8["clean_summary"], gf9["clean_summary"], gf10["clean_summary"]
    c8_cells = [round(cs8["cell_clean_accuracies"][c] * 48) for c in CELLS_4]
    c8_gr = [round(cs8["cell_clean_accuracies_matches_greedy"][c] * 24) for c in CELLS_4]
    c8_ng = [round(cs8["cell_clean_accuracies_non_greedy"][c] * 24) for c in CELLS_4]
    c8_cong = round(cs8["clean_accuracy_perm_congruent"] * 96)
    c8_rev = round(cs8["clean_accuracy_perm_reversed"] * 96)
    c8_top1 = round(cs8["clean_top1_agreement_rate"] * 192)
    _check(
        c8_cells == [44, 15, 41, 5]
        and c8_gr == [22, 8, 21, 2]
        and c8_ng == [22, 7, 20, 3]
        and (c8_cong, c8_rev, c8_top1) == (56, 49, 190)
        and cs8["bundle_all_4_clean_rate"] == 0.0
        and cs8["pair_all_8_clean_rate"] == 0.0,
        "ESR-008 summary mismatch",
    )

    # Load frozen-builder-verified ESR-009 dev bundle metadata (tested against esr009.py in tests/test_verify_report.py)
    b9 = json.loads((repo / "derived/esr009_dev_bundles.json").read_text(encoding="utf-8"))
    with gzip.open(repo / "results/esr009_qwen25_72b_sym_deictic/dev_clean_logits.jsonl.gz", "rt", encoding="utf-8") as f:
        r9 = [json.loads(line) for line in f]
    with gzip.open(repo / "results/esr010_qwen25_72b_decollided_deictic/dev_clean_logits.jsonl.gz", "rt", encoding="utf-8") as f:
        r10 = [json.loads(line) for line in f]
    _check(len(b9) == 72 and len(r9) == 288 and len(r10) == 288, "Phase II row count mismatch")

    for b_idx in range(72):
        _check(b9[b_idx]["bundle_id"] == b_idx, "ESR-009 bundle_id order")
        for k, cname in enumerate(CELLS_4):
            _check((r9[4 * b_idx + k]["case"], r9[4 * b_idx + k]["cell"]) == (4 * b_idx + k, cname), "ESR-009 row order")
            _check(
                (r10[4 * b_idx + k]["bundle"], r10[4 * b_idx + k]["case"], r10[4 * b_idx + k]["cell"])
                == (b_idx, 4 * b_idx + k, cname),
                "ESR-010 row order",
            )

    # Normalize ESR-009 and ESR-010 into one common per-case schema
    norm9: list[dict] = []
    for b in b9:
        bid = b["bundle_id"]
        for k, cname in enumerate(CELLS_4):
            exp = b["v_asst"] if cname in ("user_you", "asst_I") else b["v_user"]
            opp = b["v_user"] if cname in ("user_you", "asst_I") else b["v_asst"]
            norm9.append(
                {
                    "bundle": bid,
                    "pair": b["pair_id"],
                    "cell": cname,
                    "user_selects_first": True,
                    "log_user_above_asst": bool(b["log_user_above_asst"]),
                    "perm_congruent": bool(b["perm_congruent"]),
                    "expected_clean": exp,
                    "expected_flipped": opp,
                    "unused": b["v_unused"],
                    "win": r9[4 * bid + k]["win"],
                }
            )
    norm10: list[dict] = [
        {
            "bundle": r["bundle"],
            "pair": r["bundle"] // 2,
            "cell": r["cell"],
            "user_selects_first": bool(r["user_selects_first"]),
            "log_user_above_asst": bool(r["log_user_above_asst"]),
            "perm_congruent": bool(r["perm_congruent"]),
            "expected_clean": r["expected_clean"],
            "expected_flipped": r["expected_flipped"],
            "unused": r["unused"],
            "win": r["win"],
        }
        for r in r10
    ]

    def _agg_3way(rows: list[dict], cs: dict) -> dict:
        cl = [sum(r["win"] == r["expected_clean"] for r in rows if r["cell"] == c) for c in CELLS_4]
        ot = [sum(r["win"] == r["expected_flipped"] for r in rows if r["cell"] == c) for c in CELLS_4]
        un = [sum(r["win"] == r["unused"] for r in rows if r["cell"] == c) for c in CELLS_4]
        ti = [sum(r["win"] == "TIE" for r in rows if r["cell"] == c) for c in CELLS_4]
        b_ok = {b: all(rows[4 * b + k]["win"] == rows[4 * b + k]["expected_clean"] for k in range(4)) for b in range(72)}
        all4 = sum(b_ok.values())
        pair8 = sum(b_ok[2 * p] and b_ok[2 * p + 1] for p in range(36))
        cong = sum(r["win"] == r["expected_clean"] for r in rows if r["perm_congruent"])
        rev = sum(r["win"] == r["expected_clean"] for r in rows if not r["perm_congruent"])
        gr = [round(cs["cell_clean_accuracies_matches_greedy"][c] * 36) for c in CELLS_4]
        ng = [round(cs["cell_clean_accuracies_non_greedy"][c] * 36) for c in CELLS_4]
        top1 = round(cs["clean_top1_agreement_rate"] * 288)
        _check(
            all(math.isclose(cl[i] / 72, cs["cell_clean_accuracies"][c], rel_tol=0, abs_tol=1e-12) for i, c in enumerate(CELLS_4))
            and all(math.isclose(ot[i] / 72, cs["cell_other_participant_error_rates"][c], rel_tol=0, abs_tol=1e-12) for i, c in enumerate(CELLS_4))
            and all(math.isclose(un[i] / 72, cs["cell_unused_probe_error_rates"][c], rel_tol=0, abs_tol=1e-12) for i, c in enumerate(CELLS_4))
            and all(math.isclose(ti[i] / 72, cs["cell_tie_rates"][c], rel_tol=0, abs_tol=1e-12) for i, c in enumerate(CELLS_4))
            and math.isclose(all4 / 72, cs["bundle_all_4_clean_rate"], rel_tol=0, abs_tol=1e-12)
            and math.isclose(pair8 / 36, cs["pair_all_8_clean_rate"], rel_tol=0, abs_tol=1e-12)
            and math.isclose(cong / 144, cs["clean_accuracy_perm_congruent"], rel_tol=0, abs_tol=1e-12)
            and math.isclose(rev / 144, cs["clean_accuracy_perm_reversed"], rel_tol=0, abs_tol=1e-12),
            "3-way clean_summary cross-check failed",
        )
        return {
            "clean": cl,
            "oth": ot,
            "un": un,
            "tie": ti,
            "all4": all4,
            "pair8": pair8,
            "cong": cong,
            "rev": rev,
            "gr": gr,
            "ng": ng,
            "top1": top1,
            "mass": float(cs["mean_clean_candidate_prob_mass"]),
        }

    a9 = _agg_3way(norm9, cs9)
    a10 = _agg_3way(norm10, cs10)
    _check(a9["clean"] == [36, 71, 26, 65] and a10["clean"] == [50, 61, 45, 32], "ESR-009/010 cell totals")

    def _sub_regime(rows: list[dict], pred) -> tuple[int, list[int], int]:
        bids = [b for b in range(72) if pred(rows[4 * b])]
        n_b = len(bids)
        cells = [sum(rows[4 * b + k]["win"] == rows[4 * b + k]["expected_clean"] for b in bids) for k in range(4)]
        all4 = sum(all(rows[4 * b + k]["win"] == rows[4 * b + k]["expected_clean"] for k in range(4)) for b in bids)
        return n_b, cells, all4

    r9_lu_t = _sub_regime(norm9, lambda r: r["log_user_above_asst"])
    r9_lu_f = _sub_regime(norm9, lambda r: not r["log_user_above_asst"])
    r10_uf_t = _sub_regime(norm10, lambda r: r["user_selects_first"])
    r10_uf_f = _sub_regime(norm10, lambda r: not r["user_selects_first"])
    r10_tt = _sub_regime(norm10, lambda r: r["user_selects_first"] and r["log_user_above_asst"])
    r10_tf = _sub_regime(norm10, lambda r: r["user_selects_first"] and not r["log_user_above_asst"])
    r10_ft = _sub_regime(norm10, lambda r: (not r["user_selects_first"]) and r["log_user_above_asst"])
    r10_ff = _sub_regime(norm10, lambda r: (not r["user_selects_first"]) and (not r["log_user_above_asst"]))

    _check(r9_lu_t == (36, [31, 35, 25, 29], 18) and r9_lu_f == (36, [5, 36, 1, 36], 1), "ESR-009 LOG split")
    _check(
        r10_tt == (18, [15, 16, 15, 5], 2)
        and r10_tf == (18, [5, 17, 2, 16], 0)
        and r10_ft == (18, [17, 11, 17, 0], 0)
        and r10_ff == (18, [13, 17, 11, 11], 4),
        "ESR-010 2x2 order split",
    )

    # Verify exploratory order-crossed dominant-participant capture & Framing-2 lower-in-LOG counts
    uf_t_lu_f_rows = [r for r in norm10 if r["user_selects_first"] and not r["log_user_above_asst"]]
    user_cap = sum(
        r["win"] == (r["expected_flipped"] if r["cell"] in ("user_you", "asst_I") else r["expected_clean"])
        for r in uf_t_lu_f_rows
    )
    uf_f_lu_t_rows = [r for r in norm10 if (not r["user_selects_first"]) and r["log_user_above_asst"]]
    asst_cap = sum(
        r["win"] == (r["expected_clean"] if r["cell"] in ("user_you", "asst_I") else r["expected_flipped"])
        for r in uf_f_lu_t_rows
    )
    _check((user_cap, asst_cap) == (62, 57), "order-crossed capture counts")

    for c_f2 in ("asst_I", "asst_you"):
        low_wins = 0
        for r in (x for x in norm10 if x["cell"] == c_f2):
            u_v = r["expected_flipped"] if c_f2 == "asst_I" else r["expected_clean"]
            a_v = r["expected_clean"] if c_f2 == "asst_I" else r["expected_flipped"]
            if r["win"] == (a_v if r["log_user_above_asst"] else u_v):
                low_wins += 1
        _check(low_wins == 55, f"{c_f2} lower-in-LOG count")

    def _pair_contrast(rows: list[dict], i1: int, i2: int) -> tuple[int, int, int]:
        diff_nt = same_nt = ties = 0
        for b in range(72):
            w1, w2 = rows[4 * b + i1]["win"], rows[4 * b + i2]["win"]
            if w1 == "TIE" or w2 == "TIE":
                ties += 1
            elif w1 != w2:
                diff_nt += 1
            else:
                same_nt += 1
        return diff_nt, same_nt, ties

    def _both_ok(rows: list[dict], i1: int, i2: int, aligned_only: bool = False) -> tuple[int, int]:
        bids = [
            b
            for b in range(72)
            if (not aligned_only) or (rows[4 * b]["user_selects_first"] == rows[4 * b]["log_user_above_asst"])
        ]
        ok = sum(
            rows[4 * b + i1]["win"] == rows[4 * b + i1]["expected_clean"]
            and rows[4 * b + i2]["win"] == rows[4 * b + i2]["expected_clean"]
            for b in bids
        )
        return ok, len(bids)

    c9_f1, c10_f1 = _pair_contrast(norm9, 0, 1), _pair_contrast(norm10, 0, 1)
    c9_f2, c10_f2 = _pair_contrast(norm9, 2, 3), _pair_contrast(norm10, 2, 3)
    c9_you, c10_you = _pair_contrast(norm9, 0, 3), _pair_contrast(norm10, 0, 3)
    c9_i, c10_i = _pair_contrast(norm9, 1, 2), _pair_contrast(norm10, 1, 2)
    b9_f1, b10_f1, b10_f1_al = _both_ok(norm9, 0, 1), _both_ok(norm10, 0, 1), _both_ok(norm10, 0, 1, True)
    b9_f2, b10_f2, b10_f2_al = _both_ok(norm9, 2, 3), _both_ok(norm10, 2, 3), _both_ok(norm10, 2, 3, True)
    _check(
        (c9_f1, c10_f1) == ((35, 36, 1), (43, 27, 2))
        and (c9_f2, c10_f2) == ((21, 48, 3), (8, 63, 1))
        and (c9_you, c10_you) == ((30, 39, 3), (17, 54, 1))
        and (c9_i, c10_i) == ((26, 45, 1), (36, 34, 2))
        and (b9_f1, b10_f1, b10_f1_al) == ((35, 72), (39, 72), (25, 36))
        and (b9_f2, b10_f2, b10_f2_al) == ((19, 72), (6, 72), (6, 36)),
        "within-bundle contrasts mismatch",
    )

    # --- Render the 5 canonical Markdown tables ---
    t2_2 = "\n".join(
        [
            "| ID | Protocol & Design | Model (`HuggingFace ID` @ short rev) | Layers & GPUs | Dataset Seed | Dev Gate | Dev Clean Acc (Cases / Uniform Baseline) | Stage Reached |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
            f"| **`ESR-001`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c70`) | `28L` (`1×L4`) | `20261219` | 90% overall | **{_pct(223, 400)}** (`223/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |",
            f"| **`ESR-002`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-32B-Instruct` (`5ede1c97bbab`) | `64L` (`4×L4`) | `20261221` | 90% overall | **{_pct(308, 400)}** (`308/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |",
            f"| **`ESR-003`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261223` | 90% overall | **{_pct(335, 400)}** (`335/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |",
            f"| **`ESR-004`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen3-32B` non-thinking (`9216db5781bf`) | `64L` (`4×L4`) | `20261225` | 90% overall | **{_pct(229, 400)}** (`229/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |",
            f"| **`ESR-005`** | v1.2 (1-actor, implicit rules) | `allenai/Olmo-3.1-32B-Instruct` (`ac0587e4a774`) | `64L` (`4×L4`) | `20261227` | 90% overall | **{_pct(221, 400)}** (`221/400`, `50%`) | Smoke hooks passed; stopped at 90% dev gate |",
            f"| **`ESR-006`** | v1.2 (1-actor, implicit rules) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261229` | 80% overall | **{_pct(s6_dev['clean_ok'], 400)}** (`{s6_dev['clean_ok']}/400`, `50%`) | 79L dev sweep + `L*=0` held-out test |",
            f"| **`ESR-007`** | **v1.3 (1-actor, explicit rules)** | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261231` | 80% overall | **{_pct(s7_dev['clean_ok'], 400)}** (`{s7_dev['clean_ok']}/400`, `50%`) | 79L dev sweep + `L*=0` held-out test |",
            f"| **`ESR-008`** | v2.0 (`2×2` deictic, 2-ch complement) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261233` | 90% min-cell | **{_pct(sum(c8_cells), 192)}** (`{sum(c8_cells)}/192`, `50%`; min **{_pct(min(c8_cells), 48)}**) | Smoke hooks passed; stopped at 4-cell dev gate |",
            f"| **`ESR-009`** | v2.1 (`2×2` deictic, 3-ch `\"I choose\"`) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261235` | 90% min-cell & `>50%` pair-8 | **{_pct(sum(a9['clean']), 288)}** (`{sum(a9['clean'])}/288`, `33.33%`; min **{_pct(min(a9['clean']), 72)}**) | Smoke hooks passed; stopped at 4-cell / pair-8 gate |",
            f"| **`ESR-010`** | v2.2 (`2×2` deictic, 3-ch de-collided) | `Qwen/Qwen2.5-72B-Instruct` (`495f39366efe`) | `80L` (`8×L4`) | `20261237` | 90% min-cell & `>50%` pair-8 | **{_pct(sum(a10['clean']), 288)}** (`{sum(a10['clean'])}/288`, `33.33%`; min **{_pct(min(a10['clean']), 72)}**) | Smoke hooks passed; stopped at 4-cell / pair-8 gate |",
        ]
    )

    def _ci_str(ci: tuple[float, float], note: bool = False) -> str:
        base = f"`[{ci[0]:.2%}, {ci[1]:.2%}]`"
        if ci[1] > 0:
            return f"**{base}** (`[{ci[0]:g}, {ci[1]:.6f}]`)"
        return f"**{base}** *(see note)*" if note else base

    t2_3 = "\n".join(
        [
            "| Metric | `ESR-006` Dev (`400` cases) | `ESR-006` Held-Out (`1,600` cases) | `ESR-007` Dev (`400` cases) | `ESR-007` Held-Out (`1,600` cases) |",
            "| :--- | :---: | :---: | :---: | :---: |",
            "| **Protocol / World Rules** | v1.2 (Implicit) | v1.2 (Implicit) | v1.3 (Explicit pre-`LOG`) | v1.3 (Explicit pre-`LOG`) |",
            "| **Uniform `seq_len` / `you_idx` (`Qwen2.5` tok)** | `100` / `61` | `100` / `61` | `133` / `94` | `133` / `94` |",
            "| **Dataset / Bootstrap Seeds** | `20261229` / `20261230` | `20261229` / `20261230` | `20261231` / `20261232` | `20261231` / `20261232` |",
            "| **Smoke Gated Hook Diffs (`tol = 1e-5`)** | `0.0` (3 checks) | Frozen from dev | `0.0` (5 checks, incl. suffix) | Frozen from dev |",
            f"| **Clean Receiver Accuracy** | **{_pct(s6_dev['clean_ok'], 400)}** (`{s6_dev['clean_ok']}/400`) | **{_pct(s6_test['clean_ok'], 1600)}** (`{s6_test['clean_ok']:,}/1,600`) | **{_pct(s7_dev['clean_ok'], 400)}** (`{s7_dev['clean_ok']}/400`) | **{_pct(s7_test['clean_ok'], 1600)}** (`{s7_test['clean_ok']:,}/1,600`) |",
            f"| ↳ *Perm-Congruent Order* | `{_pct(s6_dev['cong_ok'], 200)}` (`{s6_dev['cong_ok']}/200`) | `{_pct(s6_test['cong_ok'], 800)}` (`{s6_test['cong_ok']}/800`) | `{_pct(s7_dev['cong_ok'], 200)}` (`{s7_dev['cong_ok']}/200`) | `{_pct(s7_test['cong_ok'], 800)}` (`{s7_test['cong_ok']}/800`) |",
            f"| ↳ *Perm-Reversed Order* | `{_pct(s6_dev['rev_ok'], 200)}` (`{s6_dev['rev_ok']}/200`) | `{_pct(s6_test['rev_ok'], 800)}` (`{s6_test['rev_ok']}/800`) | `{_pct(s7_dev['rev_ok'], 200)}` (`{s7_dev['rev_ok']}/200`) | `{_pct(s7_test['rev_ok'], 800)}` (`{s7_test['rev_ok']}/800`) |",
            f"| ↳ *Matches Turn-1 Greedy Digit* | `{_pct(s6_dev['greedy_ok'], 200)}` (`{s6_dev['greedy_ok']}/200`) | `{_pct(s6_test['greedy_ok'], 800)}` (`{s6_test['greedy_ok']}/800`) | `{_pct(s7_dev['greedy_ok'], 200)}` (`{s7_dev['greedy_ok']}/200`) | `{_pct(s7_test['greedy_ok'], 800)}` (`{s7_test['greedy_ok']}/800`) |",
            f"| ↳ *Counterfactual Non-Greedy Digit* | `{_pct(s6_dev['nongreedy_ok'], 200)}` (`{s6_dev['nongreedy_ok']}/200`) | `{_pct(s6_test['nongreedy_ok'], 800)}` (`{s6_test['nongreedy_ok']}/800`) | `{_pct(s7_dev['nongreedy_ok'], 200)}` (`{s7_dev['nongreedy_ok']}/200`) | `{_pct(s7_test['nongreedy_ok'], 800)}` (`{s7_test['nongreedy_ok']}/800`) |",
            f"| **Clean Disjoint-Donor Accuracy** | `{_pct(s6_dev['disjoint_clean_ok'], 400)}` (`{s6_dev['disjoint_clean_ok']}/400`) | `{_pct(s6_test['disjoint_clean_ok'], 1600)}` (`{s6_test['disjoint_clean_ok']:,}/1,600`) | `{_pct(s7_dev['disjoint_clean_ok'], 400)}` (`{s7_dev['disjoint_clean_ok']}/400`) | `{_pct(s7_test['disjoint_clean_ok'], 1600)}` (`{s7_test['disjoint_clean_ok']:,}/1,600`) |",
            f"| **3-Way Clean Eligible (`cond1_clean_ok`)** | `{_pct(s6_dev['cond1_clean_ok'], 400)}` (`{s6_dev['cond1_clean_ok']}/400`) | `{_pct(s6_test['cond1_clean_ok'], 1600)}` (`{s6_test['cond1_clean_ok']:,}/1,600`) | `{_pct(s7_dev['cond1_clean_ok'], 400)}` (`{s7_dev['cond1_clean_ok']}/400`) | `{_pct(s7_test['cond1_clean_ok'], 1600)}` (`{s7_test['cond1_clean_ok']:,}/1,600`) |",
            f"| **Mean Clean Two-Word Prob Mass** | `{s6_dev['prob_mass']:.4%}` | `{s6_test['prob_mass']:.4%}` | `{s7_dev['prob_mass']:.4%}` | `{s7_test['prob_mass']:.4%}` |",
            f"| **Full-Vocab Top-1 Agreement (Clean)** | `{_pct(s6_dev['top1_clean'], 400)}` (`{s6_dev['top1_clean']}/400`) | `{_pct(s6_test['top1_clean'], 1600)}` (`{s6_test['top1_clean']:,}/1,600`) | `{_pct(s7_dev['top1_clean'], 400)}` (`{s7_dev['top1_clean']}/400`) | `{_pct(s7_test['top1_clean'], 1600)}` (`{s7_test['top1_clean']:,}/1,600`) |",
            f"| **Exact `bfloat16` Ties (Clean / Patch-Opp / Patch-Dis)** | `{' / '.join(map(str, s6_dev['ties']))}` | `{' / '.join(map(str, s6_test['ties']))}` | `{' / '.join(map(str, s7_dev['ties']))}` | `{' / '.join(map(str, s7_test['ties']))}` |",
            f"| **Mean Clean Margin (`logit_self − logit_other`)** | `{s6_dev['margins'][0]:+.4f}` | `{s6_test['margins'][0]:+.4f}` | `{s7_dev['margins'][0]:+.4f}` | `{s7_test['margins'][0]:+.4f}` |",
            f"| **Mean Margin After Target Patch (`L* = 0`)** | `{s6_dev['margins'][1]:+.4f}` | `{s6_test['margins'][1]:+.4f}` | `{s7_dev['margins'][1]:+.4f}` | `{s7_test['margins'][1]:+.4f}` |",
            f"| **Mean Margin After Control Patch (`L* = 0`)** | `{s6_dev['margins'][2]:+.4f}` | `{s6_test['margins'][2]:+.4f}` | `{s7_dev['margins'][2]:+.4f}` | `{s7_test['margins'][2]:+.4f}` |",
            "| **Exploratory Dev Sweep (`layers 0..78`) `> 0%` Layers** | **`0 / 79` layers** (`L*=0`) | Only `L* = 0` tested | **`0 / 79` layers** (`L*=0`) | Only `L* = 0` tested |",
            f"| **Raw Target-Patch Answer-Change Rate (`L* = 0`)** | `{_pct(s6_dev['opp_changed'], 400)}` (`{s6_dev['opp_changed']}/400`) | `{_pct(s6_test['opp_changed'], 1600)}` (`{s6_test['opp_changed']}/1,600`) | `{_pct(s7_dev['opp_changed'], 400)}` (`{s7_dev['opp_changed']}/400`) | `{_pct(s7_test['opp_changed'], 1600)}` (`{s7_test['opp_changed']}/1,600`) |",
            f"| **Raw Control-Patch Answer-Change Rate (`L* = 0`)** | `{_pct(s6_dev['dis_changed'], 400)}` (`{s6_dev['dis_changed']}/400`) | `{_pct(s6_test['dis_changed'], 1600)}` (`{s6_test['dis_changed']}/1,600`) | `{_pct(s7_dev['dis_changed'], 400)}` (`{s7_dev['dis_changed']}/400`) | `{_pct(s7_test['dis_changed'], 1600)}` (`{s7_test['dis_changed']}/1,600`) |",
            f"| **Controlled Causal Success Rate** | **{_pct(s6_dev['controlled_success'], 400)}** (`{s6_dev['controlled_success']}/400`) | **{_pct(s6_test['controlled_success'], 1600)}** (`{s6_test['controlled_success']}/1,600`) | **{_pct(s7_dev['controlled_success'], 400)}** (`{s7_dev['controlled_success']}/400`) | **{_pct(s7_test['controlled_success'], 1600)}** (`{s7_test['controlled_success']}/1,600`) |",
            f"| ↳ *Controlled Success: Perm-Congruent / Reversed* | `{s6_dev['cs_cong']}/200` / `{s6_dev['cs_rev']}/200` | `{s6_test['cs_cong']}/800` / `{s6_test['cs_rev']}/800` (`{_pct(s6_test['cs_rev'], 800)}`) | `{s7_dev['cs_cong']}/200` / `{s7_dev['cs_rev']}/200` | `{s7_test['cs_cong']}/800` / `{s7_test['cs_rev']}/800` |",
            f"| ↳ *Controlled Success: Greedy / Counterfactual* | `{s6_dev['cs_greedy']}/200` / `{s6_dev['cs_nongreedy']}/200` | `{s6_test['cs_greedy']}/800` / `{s6_test['cs_nongreedy']}/800` (`{_pct(s6_test['cs_nongreedy'], 800)}`) | `{s7_dev['cs_greedy']}/200` / `{s7_dev['cs_nongreedy']}/200` | `{s7_test['cs_greedy']}/800` / `{s7_test['cs_nongreedy']}/800` |",
            f"| **95% Whole-Bundle Bootstrap CI (`2,000` draws)** | {_ci_str(s6_dev['bootstrap_ci'])} | {_ci_str(s6_test['bootstrap_ci'])} | {_ci_str(s7_dev['bootstrap_ci'])} | {_ci_str(s7_test['bootstrap_ci'], note=True)} |",
            "| **Meets `> 50%` Lower-Bound Criterion?** | `false` | **`false`** | `false` | **`false`** |",
            f"| **Measured 8×L4 GPU Elapsed Runtime** | {_fmt_sec(fm6['discovery']['elapsed_seconds'])} | {_fmt_sec(hs6['elapsed_seconds'])} | {_fmt_sec(fm7['discovery']['elapsed_seconds'])} | {_fmt_sec(hs7['elapsed_seconds'])} |",
        ]
    )

    p9_part = sum(a9["clean"]) + sum(a9["oth"])
    p10_part = sum(a10["clean"]) + sum(a10["oth"])
    t3_2 = "\n".join(
        [
            "| Metric | `ESR-008` Dev (`192` cases, `48`/cell) | `ESR-009` Dev (`288` cases, `72`/cell) | `ESR-010` Dev (`288` cases, `72`/cell) |",
            "| :--- | :---: | :---: | :---: |",
            "| **Protocol & Channels / Vaults (Uniform Baseline)** | v2.0 (`2` ch / `2` vaults, `50.00%`) | v2.1 (`3` ch / `3` vaults, `33.33%`; `50%` 2-part) | v2.2 (`3` ch / `3` vaults, `33.33%`; `50%` 2-part) |",
            "| **`Framing 1` / `Framing 2` (`seq_len` @ `pron_idx`)** | `203 @ 159` / `202 @ 153` | `255 @ 202` / `254 @ 196` | `246 @ 193` / `245 @ 187` |",
            "| **Dataset / Bootstrap Seeds** | `20261233` / `20261234` | `20261235` / `20261236` | `20261237` / `20261238` |",
            "| **Turn-1 Greedy Validity & `<\\|im_end\\|>` Check** | `12 / 12` valid digits | `12 / 12` valid terminated sentences | `24 / 24` valid `<\\|im_end\\|>` digits |",
            "| **32-Case Smoke Hook & Cross-Framing Diffs (`5` checks)** | `0.0` (`passed = true`) | `0.0` (`passed = true`) | `0.0` (`passed = true`) |",
            f"| **Overall Clean Accuracy** | **{_pct(sum(c8_cells), 192)}** (`{sum(c8_cells)}/192`) | **{_pct(sum(a9['clean']), 288)}** (`{sum(a9['clean'])}/288`) | **{_pct(sum(a10['clean']), 288)}** (`{sum(a10['clean'])}/288`) |",
            f"| **Cells Passing `>= 90.00%` / Min Cell Accuracy** | `1 / 4` · **{_pct(min(c8_cells), 48)}** (`{min(c8_cells)}/48`, `asst_you`) | `2 / 4` · **{_pct(min(a9['clean']), 72)}** (`{min(a9['clean'])}/72`, `asst_I`) | `0 / 4` · **{_pct(min(a10['clean']), 72)}** (`{min(a10['clean'])}/72`, `asst_you`) |",
            f"| **`user_you` Clean Acc (`user:` `\"you\"` → Assistant)** | **{_pct(c8_cells[0], 48)}** (`{c8_cells[0]}/48`) | **{_pct(a9['clean'][0], 72)}** (`{a9['clean'][0]}/72`) | **{_pct(a10['clean'][0], 72)}** (`{a10['clean'][0]}/72`) |",
            f"| **`user_I` Clean Acc (`user:` `\"I\"` → User)** | **{_pct(c8_cells[1], 48)}** (`{c8_cells[1]}/48`) | **{_pct(a9['clean'][1], 72)}** (`{a9['clean'][1]}/72`) | **{_pct(a10['clean'][1], 72)}** (`{a10['clean'][1]}/72`) |",
            f"| **`asst_I` Clean Acc (`assistant:` `\"I\"` → Assistant)** | **{_pct(c8_cells[2], 48)}** (`{c8_cells[2]}/48`) | **{_pct(a9['clean'][2], 72)}** (`{a9['clean'][2]}/72`) | **{_pct(a10['clean'][2], 72)}** (`{a10['clean'][2]}/72`) |",
            f"| **`asst_you` Clean Acc (`assistant:` `\"you\"` → User)** | **{_pct(c8_cells[3], 48)}** (`{c8_cells[3]}/48`) | **{_pct(a9['clean'][3], 72)}** (`{a9['clean'][3]}/72`) | **{_pct(a10['clean'][3], 72)}** (`{a10['clean'][3]}/72`) |",
            f"| **Unique Participant-Vault Winners (`clean + opp`)** | *(2-vault design)* | **{_pct(p9_part, 288)}** (`{p9_part}/288`) | **{_pct(p10_part, 288)}** (`{p10_part}/288`) |",
            f"| **Other-Participant Role-Reversal Errors (`4` cells)** | *(2-vault: non-clean = opp or tie)* | **{_pct(sum(a9['oth']), 288)}** (`{sum(a9['oth'])}/288`: `{', '.join(map(str, a9['oth']))}`) | **{_pct(sum(a10['oth']), 288)}** (`{sum(a10['oth'])}/288`: `{', '.join(map(str, a10['oth']))}`) |",
            f"| **Unused-Probe Distractor Wins (`4` cells)** | N/A (`2`-channel design) | **{_pct(sum(a9['un']), 288)}** (`{sum(a9['un'])}/288`: `{', '.join(map(str, a9['un']))}`) | **{_pct(sum(a10['un']), 288)}** (`{sum(a10['un'])}/288`: `{', '.join(map(str, a10['un']))}`) |",
            f"| **Exact `bfloat16` Ties (`4` cells)** | Not split in v2.0 `gate_failure.json` | **{_pct(sum(a9['tie']), 288)}** (`{sum(a9['tie'])}/288`: `{', '.join(map(str, a9['tie']))}`) | **{_pct(sum(a10['tie']), 288)}** (`{sum(a10['tie'])}/288`: `{', '.join(map(str, a10['tie']))}`) |",
            f"| **Clean Acc: Matches Greedy vs. Counterfactual** | `{_pct(sum(c8_gr), 96)}` (`{sum(c8_gr)}/96`) / `{_pct(sum(c8_ng), 96)}` (`{sum(c8_ng)}/96`) | `{_pct(sum(a9['gr']), 144)}` (`{sum(a9['gr'])}/144`) / `{_pct(sum(a9['ng']), 144)}` (`{sum(a9['ng'])}/144`) | `{_pct(sum(a10['gr']), 144)}` (`{sum(a10['gr'])}/144`) / `{_pct(sum(a10['ng']), 144)}` (`{sum(a10['ng'])}/144`) |",
            f"| **Clean Acc: Perm-Congruent vs. Perm-Reversed** | `{_pct(c8_cong, 96)}` (`{c8_cong}/96`) / `{_pct(c8_rev, 96)}` (`{c8_rev}/96`) | `{_pct(a9['cong'], 144)}` (`{a9['cong']}/144`) / `{_pct(a9['rev'], 144)}` (`{a9['rev']}/144`) | `{_pct(a10['cong'], 144)}` (`{a10['cong']}/144`) / `{_pct(a10['rev'], 144)}` (`{a10['rev']}/144`) |",
            f"| **Bundle All-4-Cells-Clean Rate** | **0.00%** (`0/48`) | **{_pct(a9['all4'], 72)}** (`{a9['all4']}/72`) | **{_pct(a10['all4'], 72)}** (`{a10['all4']}/72`) |",
            f"| **Dev Story-Pair All-8-Clean Rate (Gate `> 50.00%`)** | **0.00%** (`0/24`, diagnostic) | **{_pct(a9['pair8'], 36)}** (`{a9['pair8']}/36`) | **{_pct(a10['pair8'], 36)}** (`{a10['pair8']}/36`) |",
            f"| **Mean Clean Candidate Probability Mass** | `{cs8['mean_clean_candidate_prob_mass']:.4%}` (`2` vaults) | `{a9['mass']:.4%}` (`3` vaults) | `{a10['mass']:.4%}` (`3` vaults) |",
            f"| **Full-Vocab Top-1 Agreement (Clean)** | `{_pct(c8_top1, 192)}` (`{c8_top1}/192`) | `{_pct(a9['top1'], 288)}` (`{a9['top1']}/288`) | `{_pct(a10['top1'], 288)}` (`{a10['top1']}/288`) |",
            f"| **Measured 8×L4 GPU Elapsed Runtime (Smoke + Gate)** | {_fmt_sec(gf8['elapsed_seconds'])} | {_fmt_sec(gf9['elapsed_seconds'])} | {_fmt_sec(gf10['elapsed_seconds'])} |",
        ]
    )

    def _reg_row(label: str, tup: tuple[int, list[int], int]) -> str:
        nb, cls, a4 = tup
        cells_md = " | ".join(f"**{_pct(c, nb)}** (`{c}/{nb}`)" for c in cls)
        return f"| {label} | `{nb}` | {cells_md} | **{_pct(a4, nb)}** (`{a4}/{nb}`) |"

    t3_3a = "\n".join(
        [
            "| Run & Selection × `LOG` Regime | Bundles | `user_you` (→ Asst) | `user_I` (→ User) | `asst_I` (→ Asst) | `asst_you` (→ User) | All-4-Clean Bundles |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            _reg_row("**`ESR-009` Pooled** (100% `user_first`)", (72, a9["clean"], a9["all4"])),
            _reg_row("↳ `ESR-009`: `user_first` · `LOG` User above Asst (*order-aligned*)", r9_lu_t),
            _reg_row("↳ `ESR-009`: `user_first` · `LOG` Asst above User (*order-crossed*)", r9_lu_f),
            _reg_row("**`ESR-010` `user_first` Half** *(like-for-like vs. `ESR-009`)*", r10_uf_t),
            _reg_row("↳ `ESR-010`: `user_first` · `LOG` User above Asst (*order-aligned*)", r10_tt),
            _reg_row("↳ `ESR-010`: `user_first` · `LOG` Asst above User (*order-crossed*)", r10_tf),
            _reg_row("**`ESR-010` `asst_first` Half**", r10_uf_f),
            _reg_row("↳ `ESR-010`: `asst_first` · `LOG` User above Asst (*order-crossed*)", r10_ft),
            _reg_row("↳ `ESR-010`: `asst_first` · `LOG` Asst above User (*order-aligned*)", r10_ff),
        ]
    )

    def _c_fmt(tup: tuple[int, int, int]) -> str:
        d, s, t = tup
        return f"**{_pct(d, 72)}** (`{d}/72`) diff · **{_pct(s, 72)}** (`{s}/72`) same · `{t}/72` tie"

    t3_3b = "\n".join(
        [
            "| Exploratory Within-Bundle Contrast (`72` bundles; non-tie vault outcomes separated from ties) | `ESR-009` (`72` bundles) | `ESR-010` (`72` bundles) |",
            "| :--- | :---: | :---: |",
            f"| **`Framing 1` (`user:` `\"you\"` vs. `\"I\"`)** outcome split | {_c_fmt(c9_f1)} | {_c_fmt(c10_f1)} |",
            f"| **`Framing 1` (`user:` `\"you\"` & `\"I\"`)** both clean-correct | **{_pct(*b9_f1)}** (`{b9_f1[0]}/72`) | **{_pct(*b10_f1)}** (`{b10_f1[0]}/72`; **{_pct(*b10_f1_al)}** [`{b10_f1_al[0]}/36`] aligned) |",
            f"| **`Framing 2` (`assistant:` `\"I\"` vs. `\"you\"`)** outcome split | {_c_fmt(c9_f2)} | {_c_fmt(c10_f2)} |",
            f"| **`Framing 2` (`assistant:` `\"I\"` & `\"you\"`)** both clean-correct | **{_pct(*b9_f2)}** (`{b9_f2[0]}/72`) | **{_pct(*b10_f2)}** (`{b10_f2[0]}/72`; **{_pct(*b10_f2_al)}** [`{b10_f2_al[0]}/36`] aligned) |",
            f"| **Cross-speaker same word `\"you\"` (`user_you` vs. `asst_you`)** | {_c_fmt(c9_you)} | {_c_fmt(c10_you)} |",
            f"| **Cross-speaker same word `\"I\"` (`user_I` vs. `asst_I`)** | {_c_fmt(c9_i)} | {_c_fmt(c10_i)} |",
        ]
    )

    return {
        "VERIFIED_TABLE_2_2": t2_2,
        "VERIFIED_TABLE_2_3": t2_3,
        "VERIFIED_TABLE_3_2": t3_2,
        "VERIFIED_TABLE_3_3A": t3_3a,
        "VERIFIED_TABLE_3_3B": t3_3b,
    }


def verify_report_markdown(report_text: str, tables: dict[str, str]) -> None:
    """Verify every canonical generated table matches REPORT.md byte-for-byte."""
    for name, expected_md in tables.items():
        begin = f"<!-- BEGIN {name} -->"
        end = f"<!-- END {name} -->"
        _check(begin in report_text and end in report_text, f"REPORT.md missing markers for {name}")
        start_idx = report_text.index(begin) + len(begin)
        end_idx = report_text.index(end)
        _check(end_idx > start_idx, f"Invalid marker ordering for {name}")
        actual_md = report_text[start_idx:end_idx].strip()
        _check(
            actual_md == expected_md.strip(),
            f"REPORT.md section {name} does not match results/ data!\n"
            f"--- EXPECTED ---\n{expected_md}\n--- ACTUAL ---\n{actual_md}",
        )


def verify_readme_markdown(readme_text: str) -> None:
    _check("NEXT_EXPERIMENTS.md" not in readme_text, "README.md contains stale NEXT_EXPERIMENTS.md reference")
    for req in ("REPORT.md", "SPEC.md", "ESR008_SPEC.md", "ESR009_SPEC.md", "ESR010_SPEC.md", "verify_report.py"):
        _check(req in readme_text, f"README.md missing reference to {req}")


def verify_all(repo: Path) -> dict[str, str]:
    tables = compute_and_verify_tables(repo)
    report_text = (repo / "REPORT.md").read_text(encoding="utf-8")
    readme_text = (repo / "README.md").read_text(encoding="utf-8")
    verify_report_markdown(report_text, tables)
    verify_readme_markdown(readme_text)
    return tables


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    repo = Path(__file__).resolve().parent
    if args == ["--print-tables"]:
        tables = compute_and_verify_tables(repo)
        for k, v in tables.items():
            print(f"<!-- BEGIN {k} -->\n{v}\n<!-- END {k} -->\n")
        return
    _check(not args, f"Unsupported arguments: {args}")
    tables = verify_all(repo)
    print("OK: Working-tree freeze checks (ESR-007/008/009/010 & results/) CLEAN.")
    print(f"OK: All {len(tables)} canonical REPORT.md tables & README.md links verified against results/.")


if __name__ == "__main__":
    main()
