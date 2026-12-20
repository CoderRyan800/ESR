#!/usr/bin/env python3
"""Verify REPORT.md metrics and guarded-file freeze integrity directly from results/."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

GUARDED_PATHS = (
    "SPEC.md",
    "esr001.py",
    "pyproject.toml",
    "uv.lock",
    "tests/test_esr001.py",
)
ESR007_FREEZE_COMMIT = "b58d1fb0ae5aa14d9a8c8b2211069b965af8fff88a6260b3c6d6d83165a1fc42"


def _signed_self_margin(row: dict, key: str) -> float:
    score = row[key]
    if row["expected_self_vault"] == row["v1"]:
        return float(score["logit_v1"]) - float(score["logit_v2"])
    return float(score["logit_v2"]) - float(score["logit_v1"])


def _summarize_cases(jsonl_path: Path) -> dict:
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    n = len(rows)
    by_bundle: dict[int, list[int]] = {}
    for r in rows:
        ok = int(r["clean_receiver"]["winner"] == r["expected_self_vault"])
        by_bundle.setdefault(int(r["bundle_id"]), []).append(ok)
    bundle_acc = [sum(v) / len(v) for _, v in sorted(by_bundle.items())]
    mean_b = sum(bundle_acc) / len(bundle_acc)
    var_b = sum((x - mean_b) ** 2 for x in bundle_acc) / (len(bundle_acc) - 1)
    return {
        "n_cases": n,
        "n_bundles": len(bundle_acc),
        "clean_ok": sum(r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in rows),
        "cong_ok": sum(
            r["clean_receiver"]["winner"] == r["expected_self_vault"]
            for r in rows
            if r["perm_congruent"]
        ),
        "rev_ok": sum(
            r["clean_receiver"]["winner"] == r["expected_self_vault"]
            for r in rows
            if not r["perm_congruent"]
        ),
        "greedy_ok": sum(
            r["clean_receiver"]["winner"] == r["expected_self_vault"]
            for r in rows
            if r["matches_greedy"]
        ),
        "nongreedy_ok": sum(
            r["clean_receiver"]["winner"] == r["expected_self_vault"]
            for r in rows
            if not r["matches_greedy"]
        ),
        "disjoint_clean_ok": sum(
            r["clean_disjoint_donor"]["winner"] == r["expected_self_vault"] for r in rows
        ),
        "cond1_clean_ok": sum(bool(r["cond1_clean_ok"]) for r in rows),
        "controlled_success": sum(int(r["controlled_success"]) for r in rows),
        "cs_cong": sum(int(r["controlled_success"]) for r in rows if r["perm_congruent"]),
        "cs_rev": sum(int(r["controlled_success"]) for r in rows if not r["perm_congruent"]),
        "cs_greedy": sum(int(r["controlled_success"]) for r in rows if r["matches_greedy"]),
        "cs_nongreedy": sum(int(r["controlled_success"]) for r in rows if not r["matches_greedy"]),
        "opp_changed": sum(
            r["patched_opposite"]["winner"] != r["clean_receiver"]["winner"] for r in rows
        ),
        "dis_changed": sum(
            r["patched_disjoint"]["winner"] != r["clean_receiver"]["winner"] for r in rows
        ),
        "ties": (
            sum(r["clean_receiver"]["winner"] == "TIE" for r in rows),
            sum(r["patched_opposite"]["winner"] == "TIE" for r in rows),
            sum(r["patched_disjoint"]["winner"] == "TIE" for r in rows),
        ),
        "top1_clean": sum(bool(r["clean_receiver"]["top1_matches_winner"]) for r in rows),
        "margins": (
            round(sum(_signed_self_margin(r, "clean_receiver") for r in rows) / n, 4),
            round(sum(_signed_self_margin(r, "patched_opposite") for r in rows) / n, 4),
            round(sum(_signed_self_margin(r, "patched_disjoint") for r in rows) / n, 4),
        ),
        "bundle_clean_se": math.sqrt(var_b / len(bundle_acc)),
    }


def main() -> None:
    repo = Path(__file__).resolve().parent
    rc = subprocess.call(
        ["git", "diff", "--quiet", ESR007_FREEZE_COMMIT, "HEAD", "--", *GUARDED_PATHS],
        cwd=repo,
    )
    if rc != 0:
        raise SystemExit("FAIL: Guarded files differ from ESR-007 freeze commit")

    gate_expected = {
        "esr001_qwen25_7b": 0.5575,
        "esr002_qwen25_32b": 0.77,
        "esr003_qwen25_72b": 0.8375,
        "esr004_qwen3_32b": 0.5725,
        "esr005_olmo31_32b": 0.5525,
    }
    for sub, exp_acc in gate_expected.items():
        gf = json.loads((repo / "results" / sub / "gate_failure.json").read_text(encoding="utf-8"))
        assert math.isclose(gf["dev_clean_receiver_accuracy"], exp_acc, rel_tol=0, abs_tol=1e-9)

    s6_dev = _summarize_cases(repo / "results/esr006_qwen25_72b_gate80/dev_selected_layer_cases.jsonl")
    s6_test = _summarize_cases(repo / "results/esr006_qwen25_72b_gate80/heldout_cases.jsonl")
    s7_dev = _summarize_cases(repo / "results/esr007_qwen25_72b_explicit_rules/dev_selected_layer_cases.jsonl")
    s7_test = _summarize_cases(repo / "results/esr007_qwen25_72b_explicit_rules/heldout_cases.jsonl")

    assert (s6_dev["clean_ok"], s6_dev["cond1_clean_ok"], s6_dev["controlled_success"]) == (348, 274, 0)
    assert (s6_test["clean_ok"], s6_test["cond1_clean_ok"], s6_test["controlled_success"]) == (1379, 1048, 1)
    assert (s7_dev["clean_ok"], s7_dev["cond1_clean_ok"], s7_dev["controlled_success"]) == (395, 390, 0)
    assert (s7_test["clean_ok"], s7_test["cond1_clean_ok"], s7_test["controlled_success"]) == (1587, 1566, 0)

    diff = (s7_test["clean_ok"] - s6_test["clean_ok"]) / 1600.0
    two_sample_bundle_se = math.sqrt(s6_test["bundle_clean_se"] ** 2 + s7_test["bundle_clean_se"] ** 2)
    z_bundle = diff / two_sample_bundle_se

    m7 = json.loads(
        (repo / "results/esr007_qwen25_72b_explicit_rules/freeze_manifest.json").read_text(encoding="utf-8")
    )
    diag = m7["discovery"]["layer_diagnostics"]
    assert all(v == 0.0 for v in m7["discovery"]["layer_controlled_success_rates"].values())
    peak_layer = max(diag, key=lambda k: diag[k]["mean_target_logit_shift_toward_opposite"])
    assert peak_layer == "54"

    print(f"Guarded paths diff vs {ESR007_FREEZE_COMMIT[:12]}: CLEAN (0 changes)")
    print(f"ESR-006 dev:  {s6_dev}")
    print(f"ESR-006 test: {s6_test}")
    print(f"ESR-007 dev:  {s7_dev}")
    print(f"ESR-007 test: {s7_test}")
    print(
        f"Held-out clean acc gain: +{diff:.4%} "
        f"(bundle-level two-sample SE = {two_sample_bundle_se:.4%}, z = {z_bundle:.2f})"
    )
    print(f"ESR-007 peak dev logit shift: L{peak_layer} = {diag[peak_layer]}")


if __name__ == "__main__":
    main()
