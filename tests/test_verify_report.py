"""Regression tests anchoring derived ESR-009 metadata and verifying verify_report.py tamper detection."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest

import esr009
import verify_report


def test_derived_esr009_dev_bundles_matches_frozen_builder() -> None:
    repo = Path(__file__).resolve().parents[1]
    derived = json.loads((repo / "derived/esr009_dev_bundles.json").read_text(encoding="utf-8"))
    dev_bundles, _ = esr009.build_paired_bundles(esr009.ESR009_SPEC.dataset_seed)
    assert len(derived) == len(dev_bundles) == 72

    for row, b in zip(derived, dev_bundles, strict=True):
        ra, ru, run = esr009.S3_PERMS[b.log_perm_idx]
        aa, au, aun = esr009.S3_PERMS[b.ans_perm_idx]
        vt = (b.v1, b.v2, b.v3)
        assert row == {
            "bundle_id": b.bundle_id,
            "pair_id": b.pair_id,
            "partner_bundle_id": b.partner_bundle_id,
            "v_asst": vt[aa],
            "v_user": vt[au],
            "v_unused": vt[aun],
            "r_asst": ra,
            "r_user": ru,
            "r_unused": run,
            "log_user_above_asst": ru < ra,
            "perm_congruent": b.perm_congruent,
        }


def test_verify_report_byte_exact_tables_duplicate_ids_and_decision_flag_tamper() -> None:
    repo = Path(__file__).resolve().parents[1]
    # Table verification works both with and without git freeze checks
    tables_no_git = verify_report.verify_all(repo, check_git_freezes=False)
    tables = verify_report.verify_all(repo, check_git_freezes=True)
    assert tables == tables_no_git and len(tables) == 8

    report_text = (repo / "REPORT.md").read_text(encoding="utf-8")

    # 1. Numerical tamper inside a canonical table must be caught
    num_tamper = report_text.replace("268/288", "269/288", 1)
    assert num_tamper != report_text
    with pytest.raises(RuntimeError, match="does not match results/ data byte-for-byte"):
        verify_report.verify_report_markdown(num_tamper, tables)

    # 2. Boundary whitespace tamper inside markers must be caught (no .strip() slack)
    ws_tamper = report_text.replace("\n<!-- END VERIFIED_TABLE_4_2 -->", " \n<!-- END VERIFIED_TABLE_4_2 -->", 1)
    assert ws_tamper != report_text
    with pytest.raises(RuntimeError, match="does not match results/ data byte-for-byte"):
        verify_report.verify_report_markdown(ws_tamper, tables)

    # 3. Duplicate item_id in _paired_cluster_delta must be rejected
    dup_rows = [{"item_id": 0, "cluster_id": 0, "correct": 1}, {"item_id": 0, "cluster_id": 0, "correct": 1}]
    with pytest.raises(RuntimeError, match="Duplicate item_id"):
        verify_report._paired_cluster_delta(
            dup_rows, dup_rows, 20261240, expected_clusters=1, expected_cluster_size=2
        )

    # 4. Flipped archived confirmational decision flag in summary JSON must be caught against derived threshold
    hs11 = json.loads(
        (repo / "results/esr011_qwen25_72b_chalkboard_epistemic/heldout/heldout_summary.json").read_text(
            encoding="utf-8"
        )
    )
    bad_summary = copy.deepcopy(hs11["heldout"])
    bad_summary["assay_a_deictic"]["meets_confirmational_criteria"] = False
    with pytest.raises(RuntimeError, match="Assay A derived confirmational flag does not match"):
        verify_report._summarize_esr011_split(
            repo / "results/esr011_qwen25_72b_chalkboard_epistemic/heldout/heldout_cases.jsonl.gz",
            bad_summary,
        )
