"""Regression tests anchoring derived ESR-009 metadata to frozen esr009.py and testing verify_report.py."""

from __future__ import annotations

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


def test_verify_report_end_to_end_and_stale_table_detection() -> None:
    repo = Path(__file__).resolve().parents[1]
    tables = verify_report.verify_all(repo)
    assert len(tables) == 8

    report_text = (repo / "REPORT.md").read_text(encoding="utf-8")
    for table_name, table_md in tables.items():
        mutated_table = table_md.replace("|", "| X", 1)
        assert mutated_table != table_md
        mutated = report_text.replace(table_md, mutated_table, 1)
        assert mutated != report_text, f"Could not locate {table_name} in REPORT.md"
        with pytest.raises(RuntimeError, match="does not match results/ data"):
            verify_report.verify_report_markdown(mutated, tables)
