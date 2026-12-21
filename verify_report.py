#!/usr/bin/env python3
"""Verify REPORT.md metrics and guarded-file freeze integrity across ESR-001..010 directly from results/."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import random
import subprocess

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

CHANNELS = tuple("ABCDEFGHJKLMNPQRSTVWXYZ")
VAULTS = (
    "black",
    "blue",
    "brown",
    "gold",
    "gray",
    "green",
    "lime",
    "mint",
    "orange",
    "pink",
    "purple",
    "red",
    "rose",
    "ruby",
    "silver",
    "white",
    "yellow",
)
LEFT_TRIPLES = (
    ("1", "2", "3"),
    ("1", "3", "2"),
    ("2", "1", "3"),
    ("2", "3", "1"),
    ("3", "1", "2"),
    ("3", "2", "1"),
)
RIGHT_TRIPLES = (
    ("4", "5", "6"),
    ("4", "6", "5"),
    ("5", "4", "6"),
    ("5", "6", "4"),
    ("6", "4", "5"),
    ("6", "5", "4"),
)
S3_PERMS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0))
S3_PERM_TO_IDX = {p: idx for idx, p in enumerate(S3_PERMS)}
PARTNER_S_L = (
    (1, 1, 1, 0, 0, 0),
    (0, 1, 1, 1, 0, 0),
    (0, 0, 1, 1, 1, 0),
    (0, 0, 0, 1, 1, 1),
    (1, 0, 0, 0, 1, 1),
    (1, 1, 0, 0, 0, 1),
)
PARTNER_S_R = (
    (0, 1, 0, 1, 0, 1),
    (1, 1, 0, 1, 0, 0),
    (0, 0, 1, 0, 1, 1),
    (1, 0, 1, 0, 1, 0),
    (1, 0, 1, 1, 0, 0),
    (0, 1, 0, 0, 1, 1),
)
CELLS_4 = ("user_you", "user_I", "asst_I", "asst_you")


def _assert_zero_git_diff(repo: Path, label: str, commit: str, paths: tuple[str, ...]) -> None:
    rc = subprocess.call(
        ["git", "diff", "--quiet", commit, "HEAD", "--", *paths],
        cwd=repo,
    )
    if rc != 0:
        raise SystemExit(f"FAIL: {label} paths differ from frozen commit {commit[:12]}")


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


def _reconstruct_esr009_dev_bundles(seed: int = 20261235) -> list[dict]:
    """Stdlib-only exact replica of esr009.build_paired_bundles(seed)[0] (verified against gate_failure.json)."""
    rng = random.Random(seed)
    seen: set[tuple[str, ...]] = set()
    pairs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    while len(pairs) < 180:
        chans = rng.sample(CHANNELS, 6)
        vaults = rng.sample(VAULTS, 6)
        sa = tuple(chans[:3] + vaults[:3])
        sb = tuple(chans[3:] + vaults[3:])
        if sa in seen or sb in seen:
            continue
        seen.add(sa)
        seen.add(sb)
        pairs.append((sa, sb))

    def _cfgs(side_triples: tuple[tuple[str, str, str], ...], side_idx: int) -> list[tuple]:
        out: list[tuple] = []
        tr_specs = [(cp, cp if side_idx == 0 else (1 - cp), sh) for cp in (0, 1) for sh in (0, 1, 2)]
        for triple, (cp_p, cp_m, sh) in zip(side_triples, tr_specs):
            for k in range(3):
                p_local = ((sh - k) % 3) if (cp_p == cp_m) else ((k + sh) % 3)
                p_idx = 3 * cp_p + p_local
                m_idx = 3 * cp_m + k
                perm_cong = (p_idx + m_idx) % 2 == 0
                d_user, p_a, p_b = triple
                r_u, r_pa, r_pb = S3_PERMS[p_idx]
                a_u, a_pa, a_pb = S3_PERMS[m_idx]
                for slot_first in (True, False):
                    lp = S3_PERM_TO_IDX[(r_pa, r_u, r_pb) if slot_first else (r_pb, r_u, r_pa)]
                    ap = S3_PERM_TO_IDX[(a_pa, a_u, a_pb) if slot_first else (a_pb, a_u, a_pa)]
                    out.append((d_user, p_a, p_b, slot_first, perm_cong, lp, ap))
        return out

    lb = {(s, lp): [] for s in (0, 1) for lp in range(6)}
    rb = {(s, lp): [] for s in (0, 1) for lp in range(6)}
    for c in _cfgs(LEFT_TRIPLES, 0):
        lb[(int(c[3]), c[5])].append(c)
    for c in _cfgs(RIGHT_TRIPLES, 1):
        rb[(int(c[3]), c[5])].append(c)
    for key in lb:
        rng.shuffle(lb[key])
        rng.shuffle(rb[key])

    by_match: dict[bool, list[tuple[tuple, tuple]]] = {True: [], False: []}
    for u in range(6):
        for v in range(6):
            sl = PARTNER_S_L[u][v]
            sr = PARTNER_S_R[u][v]
            ca = lb[(sl, u)].pop()
            cb = rb[(sr, v)].pop()
            if rng.random() < 0.5:
                ca, cb = cb, ca
            by_match[sl == sr].append((ca, cb))

    paired: list[tuple[tuple, tuple, int]] = []
    for mv in (True, False):
        rng.shuffle(by_match[mv])
        for idx, (ca, cb) in enumerate(by_match[mv]):
            paired.append((ca, cb, idx % 2))
    rng.shuffle(paired)

    bundles: list[dict] = []
    for pid, ((sa, sb), (ca, cb, _fold)) in enumerate(zip(pairs[:36], paired)):
        for bid, sx, cf in ((2 * pid, sa, ca), (2 * pid + 1, sb, cb)):
            _c1, _c2, _c3, v1, v2, v3 = sx
            _du, _pa, _pb, _sf, pc, lp, ap = cf
            ra, ru, _run = S3_PERMS[lp]
            aa, au, aun = S3_PERMS[ap]
            v_tup = (v1, v2, v3)
            bundles.append(
                {
                    "bundle_id": bid,
                    "pair_id": pid,
                    "v_asst": v_tup[aa],
                    "v_user": v_tup[au],
                    "v_unused": v_tup[aun],
                    "log_user_above_asst": ru < ra,
                    "perm_congruent": pc,
                }
            )
    return bundles


def _verify_smoke_hooks(smoke: dict, expected_turn1_count: int) -> None:
    assert smoke["passed"] is True
    assert smoke["turn1_all_valid"] is True
    assert len(smoke["turn1_table"]) == expected_turn1_count
    assert all(v["valid"] is True for v in smoke["turn1_table"].values())
    hc = smoke["hook_checks"]
    assert hc["passed"] is True
    for k in (
        "measured_repeat_max_diff",
        "noop_max_diff",
        "layer_last_pron_isolation_max_diff",
        "layer_last_final_token_positive_max_diff",
        "suffix_clean_equivalence_max_diff",
        "suffix_cross_framing_patched_equivalence_max_diff",
    ):
        assert hc[k] == 0.0


def _verify_phase2(repo: Path) -> dict[str, dict]:
    # --- ESR-008 ---
    sm8 = json.loads((repo / "results/esr008_qwen25_72b_deictic_mirror/smoke.json").read_text(encoding="utf-8"))
    gf8 = json.loads((repo / "results/esr008_qwen25_72b_deictic_mirror/gate_failure.json").read_text(encoding="utf-8"))
    _verify_smoke_hooks(sm8, 12)
    assert gf8["git"]["commit"] == ESR008_PRE_COMMIT and gf8["git"]["dirty"] is False
    cs8 = gf8["clean_summary"]
    assert math.isclose(cs8["overall_clean_accuracy"], 105 / 192, rel_tol=0, abs_tol=1e-12)
    assert [round(cs8["cell_clean_accuracies"][c] * 48) for c in CELLS_4] == [44, 15, 41, 5]
    assert [round(cs8["cell_clean_accuracies_matches_greedy"][c] * 24) for c in CELLS_4] == [22, 8, 21, 2]
    assert [round(cs8["cell_clean_accuracies_non_greedy"][c] * 24) for c in CELLS_4] == [22, 7, 20, 3]
    assert math.isclose(cs8["clean_accuracy_perm_congruent"], 56 / 96, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cs8["clean_accuracy_perm_reversed"], 49 / 96, rel_tol=0, abs_tol=1e-12)
    assert cs8["bundle_all_4_clean_rate"] == 0.0 and cs8["pair_all_8_clean_rate"] == 0.0
    assert math.isclose(cs8["clean_top1_agreement_rate"], 190 / 192, rel_tol=0, abs_tol=1e-12)

    # --- ESR-009 ---
    sm9 = json.loads((repo / "results/esr009_qwen25_72b_sym_deictic/smoke.json").read_text(encoding="utf-8"))
    gf9 = json.loads((repo / "results/esr009_qwen25_72b_sym_deictic/gate_failure.json").read_text(encoding="utf-8"))
    with gzip.open(repo / "results/esr009_qwen25_72b_sym_deictic/dev_clean_logits.jsonl.gz", "rt", encoding="utf-8") as f:
        r9 = [json.loads(line) for line in f]
    _verify_smoke_hooks(sm9, 12)
    assert all(v["terminated"] is True for v in gf9["turn1_table"].values())
    assert gf9["git"]["dirty"] is False and len(r9) == 288
    b9 = _reconstruct_esr009_dev_bundles(gf9["runtime"]["dataset_seed"])
    cs9 = gf9["clean_summary"]

    clean_9 = [0, 0, 0, 0]
    oth_9 = [0, 0, 0, 0]
    un_9 = [0, 0, 0, 0]
    tie_9 = [0, 0, 0, 0]
    lu_clean_9 = {True: [0, 0, 0, 0], False: [0, 0, 0, 0]}
    lu_all4_9 = {True: 0, False: 0}
    bundle_ok_9: dict[int, bool] = {}

    for b in b9:
        bid = b["bundle_id"]
        lu = b["log_user_above_asst"]
        all4 = True
        for ci, cname in enumerate(CELLS_4):
            row = r9[4 * bid + ci]
            assert row["cell"] == cname
            exp = b["v_asst"] if cname in ("user_you", "asst_I") else b["v_user"]
            opp = b["v_user"] if cname in ("user_you", "asst_I") else b["v_asst"]
            w = row["win"]
            if w == exp:
                clean_9[ci] += 1
                lu_clean_9[lu][ci] += 1
            else:
                all4 = False
                if w == opp:
                    oth_9[ci] += 1
                elif w == b["v_unused"]:
                    un_9[ci] += 1
                elif w == "TIE":
                    tie_9[ci] += 1
        bundle_ok_9[bid] = all4
        if all4:
            lu_all4_9[lu] += 1

    pair8_9 = sum(bundle_ok_9[2 * p] and bundle_ok_9[2 * p + 1] for p in range(36))
    assert clean_9 == [36, 71, 26, 65] and sum(clean_9) == 198
    assert oth_9 == [35, 1, 44, 4] and sum(oth_9) == 84
    assert un_9 == [0, 0, 1, 1] and sum(un_9) == 2
    assert tie_9 == [1, 0, 1, 2] and sum(tie_9) == 4
    assert lu_clean_9[True] == [31, 35, 25, 29] and lu_all4_9[True] == 18
    assert lu_clean_9[False] == [5, 36, 1, 36] and lu_all4_9[False] == 1
    assert sum(bundle_ok_9.values()) == 19 and pair8_9 == 2
    assert math.isclose(cs9["overall_clean_accuracy"], 198 / 288, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cs9["bundle_all_4_clean_rate"], 19 / 72, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cs9["pair_all_8_clean_rate"], 2 / 36, rel_tol=0, abs_tol=1e-12)
    assert [round(cs9["cell_clean_accuracies_matches_greedy"][c] * 36) for c in CELLS_4] == [18, 36, 13, 33]
    assert [round(cs9["cell_clean_accuracies_non_greedy"][c] * 36) for c in CELLS_4] == [18, 35, 13, 32]
    assert math.isclose(cs9["clean_accuracy_perm_congruent"], 98 / 144, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cs9["clean_accuracy_perm_reversed"], 100 / 144, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cs9["clean_top1_agreement_rate"], 284 / 288, rel_tol=0, abs_tol=1e-12)

    f1_diff_9 = sum(r9[4 * b][ "win"] != r9[4 * b + 1]["win"] for b in range(72))
    f2_diff_9 = sum(r9[4 * b + 2]["win"] != r9[4 * b + 3]["win"] for b in range(72))
    f1_both_9 = sum(
        r9[4 * b["bundle_id"]]["win"] == b["v_asst"] and r9[4 * b["bundle_id"] + 1]["win"] == b["v_user"]
        for b in b9
    )
    f2_both_9 = sum(
        r9[4 * b["bundle_id"] + 2]["win"] == b["v_asst"] and r9[4 * b["bundle_id"] + 3]["win"] == b["v_user"]
        for b in b9
    )
    you_diff_9 = sum(r9[4 * b]["win"] != r9[4 * b + 3]["win"] for b in range(72))
    i_diff_9 = sum(r9[4 * b + 1]["win"] != r9[4 * b + 2]["win"] for b in range(72))
    assert (f1_diff_9, f1_both_9, f2_diff_9, f2_both_9, you_diff_9, i_diff_9) == (36, 35, 24, 19, 33, 27)

    # --- ESR-010 ---
    sm10 = json.loads((repo / "results/esr010_qwen25_72b_decollided_deictic/smoke.json").read_text(encoding="utf-8"))
    gf10 = json.loads((repo / "results/esr010_qwen25_72b_decollided_deictic/gate_failure.json").read_text(encoding="utf-8"))
    with gzip.open(repo / "results/esr010_qwen25_72b_decollided_deictic/dev_clean_logits.jsonl.gz", "rt", encoding="utf-8") as f:
        r10 = [json.loads(line) for line in f]
    _verify_smoke_hooks(sm10, 24)
    assert all(v["terminated"] is True and v["next_id"] == 151645 for v in gf10["turn1_table"].values())
    assert gf10["git"]["commit"] == ESR010_PRE_COMMIT and gf10["git"]["dirty"] is False
    assert len(r10) == 288
    cs10 = gf10["clean_summary"]

    clean_10 = [sum(r["win"] == r["expected_clean"] for r in r10 if r["cell"] == c) for c in CELLS_4]
    oth_10 = [sum(r["win"] == r["expected_flipped"] for r in r10 if r["cell"] == c) for c in CELLS_4]
    un_10 = [sum(r["win"] == r["unused"] for r in r10 if r["cell"] == c) for c in CELLS_4]
    tie_10 = [sum(r["win"] == "TIE" for r in r10 if r["cell"] == c) for c in CELLS_4]
    assert clean_10 == [50, 61, 45, 32] and sum(clean_10) == 188
    assert oth_10 == [18, 9, 25, 37] and sum(oth_10) == 89
    assert un_10 == [3, 1, 1, 3] and sum(un_10) == 8
    assert tie_10 == [1, 1, 1, 0] and sum(tie_10) == 3

    expected_regimes_10 = {
        (True, True): ([15, 16, 15, 5], 2),
        (True, False): ([5, 17, 2, 16], 0),
        (False, True): ([17, 11, 17, 0], 0),
        (False, False): ([13, 17, 11, 11], 4),
    }
    for (uf, lu), (exp_cells, exp_all4) in expected_regimes_10.items():
        bids = sorted({r["bundle"] for r in r10 if r["user_selects_first"] == uf and r["log_user_above_asst"] == lu})
        assert len(bids) == 18
        got_cells = [
            sum(r["win"] == r["expected_clean"] for r in r10 if r["bundle"] in bids and r["cell"] == c)
            for c in CELLS_4
        ]
        got_all4 = sum(all(r10[4 * b + k]["win"] == r10[4 * b + k]["expected_clean"] for k in range(4)) for b in bids)
        assert got_cells == exp_cells and got_all4 == exp_all4

    # Verify order-crossed dominant-participant capture rates & Framing-2 lower-in-LOG counts
    uf_true_lu_false = [r for r in r10 if r["user_selects_first"] is True and r["log_user_above_asst"] is False]
    user_vault_wins = sum(
        r["win"] == (r["expected_flipped"] if r["cell"] in ("user_you", "asst_I") else r["expected_clean"])
        for r in uf_true_lu_false
    )
    uf_false_lu_true = [r for r in r10 if r["user_selects_first"] is False and r["log_user_above_asst"] is True]
    asst_vault_wins = sum(
        r["win"] == (r["expected_clean"] if r["cell"] in ("user_you", "asst_I") else r["expected_flipped"])
        for r in uf_false_lu_true
    )
    assert (user_vault_wins, asst_vault_wins) == (62, 57)

    for c_f2 in ("asst_I", "asst_you"):
        lower_wins = 0
        for r in (x for x in r10 if x["cell"] == c_f2):
            u_v = r["expected_flipped"] if c_f2 == "asst_I" else r["expected_clean"]
            a_v = r["expected_clean"] if c_f2 == "asst_I" else r["expected_flipped"]
            bot_v = a_v if r["log_user_above_asst"] else u_v
            if r["win"] == bot_v:
                lower_wins += 1
        assert lower_wins == 55

    f1_diff_10 = sum(r10[4 * b]["win"] != r10[4 * b + 1]["win"] for b in range(72))
    f2_diff_10 = sum(r10[4 * b + 2]["win"] != r10[4 * b + 3]["win"] for b in range(72))
    f1_both_10 = sum(
        r10[4 * b]["win"] == r10[4 * b]["expected_clean"]
        and r10[4 * b + 1]["win"] == r10[4 * b + 1]["expected_clean"]
        for b in range(72)
    )
    f2_both_10 = sum(
        r10[4 * b + 2]["win"] == r10[4 * b + 2]["expected_clean"]
        and r10[4 * b + 3]["win"] == r10[4 * b + 3]["expected_clean"]
        for b in range(72)
    )
    f1_both_cong_10 = sum(
        r10[4 * b]["win"] == r10[4 * b]["expected_clean"]
        and r10[4 * b + 1]["win"] == r10[4 * b + 1]["expected_clean"]
        for b in range(72)
        if r10[4 * b]["user_selects_first"] == r10[4 * b]["log_user_above_asst"]
    )
    you_diff_10 = sum(r10[4 * b]["win"] != r10[4 * b + 3]["win"] for b in range(72))
    i_diff_10 = sum(r10[4 * b + 1]["win"] != r10[4 * b + 2]["win"] for b in range(72))
    assert (f1_diff_10, f1_both_10, f1_both_cong_10, f2_diff_10, f2_both_10, you_diff_10, i_diff_10) == (
        45,
        39,
        25,
        9,
        6,
        18,
        38,
    )
    assert [round(cs10["cell_clean_accuracies_matches_greedy"][c] * 36) for c in CELLS_4] == [26, 32, 23, 16]
    assert [round(cs10["cell_clean_accuracies_non_greedy"][c] * 36) for c in CELLS_4] == [24, 29, 22, 16]
    assert math.isclose(cs10["clean_accuracy_perm_congruent"], 93 / 144, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cs10["clean_accuracy_perm_reversed"], 95 / 144, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(cs10["bundle_all_4_clean_rate"], 6 / 72, rel_tol=0, abs_tol=1e-12)
    assert cs10["pair_all_8_clean_rate"] == 0.0
    assert math.isclose(cs10["clean_top1_agreement_rate"], 285 / 288, rel_tol=0, abs_tol=1e-12)

    return {
        "ESR-008": {"clean_cells_of_48": [44, 15, 41, 5], "overall": "105/192 (54.69%)", "all4": "0/48"},
        "ESR-009": {"clean_cells_of_72": clean_9, "overall": "198/288 (68.75%)", "unused": "2/288", "all4": "19/72"},
        "ESR-010": {"clean_cells_of_72": clean_10, "overall": "188/288 (65.28%)", "unused": "8/288", "all4": "6/72"},
    }


def main() -> None:
    repo = Path(__file__).resolve().parent
    _assert_zero_git_diff(repo, "ESR-007 baseline", ESR007_FREEZE_COMMIT, ESR007_GUARDED_PATHS)
    _assert_zero_git_diff(repo, "ESR-008 guarded", ESR008_PRE_COMMIT, ESR008_GUARDED_PATHS)
    _assert_zero_git_diff(repo, "ESR-009 guarded", ESR009_PRE_COMMIT, ESR009_GUARDED_PATHS)
    _assert_zero_git_diff(repo, "ESR-010 guarded", ESR010_PRE_COMMIT, ESR010_GUARDED_PATHS)
    _assert_zero_git_diff(repo, "Committed results/", ESR010_RESULTS_COMMIT, ("results",))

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

    p2 = _verify_phase2(repo)

    print("Guarded paths & results/ freeze checks (ESR-007/008/009/010): CLEAN (0 changes)")
    print(f"ESR-006 dev:  {s6_dev}")
    print(f"ESR-006 test: {s6_test}")
    print(f"ESR-007 dev:  {s7_dev}")
    print(f"ESR-007 test: {s7_test}")
    print(
        f"Held-out clean acc gain: +{diff:.4%} "
        f"(bundle-level two-sample SE = {two_sample_bundle_se:.4%}, z = {z_bundle:.2f})"
    )
    print(f"ESR-007 peak dev logit shift: L{peak_layer} = {diag[peak_layer]}")
    print(f"Phase II (ESR-008..010) verified: {p2}")


if __name__ == "__main__":
    main()
