from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from accelerate.hooks import AlignDevicesHook, add_hook_to_module
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import esr001
import esr009


@pytest.fixture(scope="module")
def qwen_tokenizer():
    return AutoTokenizer.from_pretrained(
        esr009.ESR009_SPEC.model_id, revision=esr009.ESR009_SPEC.model_revision
    )


@pytest.fixture(scope="module")
def verified_esr009_dataset(qwen_tokenizer):
    scored_ids = esr009.verify_esr009_vocabularies(qwen_tokenizer)
    dev_b, test_b = esr009.build_paired_bundles(seed=esr009.ESR009_SPEC.dataset_seed)
    dev_c, test_c = esr009.render_all_deictic_cases(dev_b, test_b, qwen_tokenizer, scored_ids)
    return scored_ids, dev_b, test_b, dev_c, test_c


def _git_commit(repo: Path, msg: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", msg],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _init_esr009_sha256_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-b", "main", "--object-format=sha256"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    for rel in esr009.ESR009_GUARDED_PATHS:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\n", encoding="utf-8")
    return _git_commit(repo, "init")


def _reference_single_layer_hooks(
    model: Any,
    cases: list[esr009.SymDeicticCase],
    layer_idx: int,
    donor_banks: dict[str, dict[int, torch.Tensor]],
    device: torch.device,
    batch_size: int = 5,
) -> dict[str, list[esr009.DecisionScore3]]:
    """Independent full-hook reference evaluator used only in tests to verify evaluate_interventions_fast."""
    n = len(cases)
    out: dict[str, list[esr009.DecisionScore3 | None]] = {
        name: [None] * n for name in donor_banks
    }
    for spk in ("user", "assistant"):
        grp = [idx for idx, c in enumerate(cases) if c.speaker == spk]
        pidx = cases[grp[0]].pron_idx
        for start in range(0, len(grp), batch_size):
            b_idxs = grp[start : start + batch_size]
            batch = [cases[i] for i in b_idxs]
            ids = torch.tensor([c.input_ids for c in batch], device=device)
            idx_t = torch.tensor(b_idxs, dtype=torch.long)
            for name in donor_banks:
                logits, _ = esr001.forward_final_logits(
                    model,
                    ids,
                    patch_layer=layer_idx,
                    patch_pos=pidx,
                    donor_vecs=donor_banks[name][layer_idx][idx_t],
                )
                b_scores = esr009.score_decisions_3(logits, batch)
                for loc_i, orig_i in enumerate(b_idxs):
                    out[name][orig_i] = b_scores[loc_i]
    return {name: [s for s in out[name] if s is not None] for name in donor_banks}


def test_paired_disjointness_hidden_choice_invariance_and_uncoupled_positions(verified_esr009_dataset):
    _, dev_b, test_b, dev_c, test_c = verified_esr009_dataset
    assert len(dev_b) == 72 and len(dev_c) == 288
    assert len(test_b) == 288 and len(test_c) == 1152
    meta = esr009.esr009_runtime_metadata(torch.device("cpu"), torch.float32, esr009.ESR009_SPEC)
    assert meta["explicit_world_rules"] is True
    assert meta["system_prompt"] == esr009.SYM_SYSTEM_RULES

    # 1. Neutral third-person system rules AND bridge line contain ZERO occurrences of I/my/you/your.
    pron_re = re.compile(r"\b(?:i|my|mine|myself|you|your|yours|yourself)\b", re.I)
    assert pron_re.search(esr009.SYM_SYSTEM_RULES) is None
    assert pron_re.search(esr009.BRIDGE_LINE) is None

    # 2. All 360 6-tuples distinct; paired stories share zero digits, channels, or vaults;
    #    held-out has exact 2/2 slot_match INSIDE EVERY (log_perm_L, log_perm_R) cell;
    #    and dev partner S_L/S_R never let one side's log_perm determine either offer slot!
    all_sextuples = [(b.c1, b.c2, b.c3, b.v1, b.v2, b.v3) for b in dev_b + test_b]
    assert len(set(all_sextuples)) == 360

    left_set = {"1", "2", "3"}
    for split_b, expected_pairs in ((dev_b, 36), (test_b, 144)):
        b_map = {b.bundle_id: b for b in split_b}
        lp_grid = Counter()
        cell_slot_match = Counter()
        slot_matches = Counter()
        diag_slot_matches = Counter()
        l_to_sr = Counter()
        r_to_sl = Counter()
        for pid in range(expected_pairs):
            ba, bb = b_map[2 * pid], b_map[2 * pid + 1]
            assert ba.partner_bundle_id == bb.bundle_id and bb.partner_bundle_id == ba.bundle_id
            assert ba.fold == bb.fold
            da = {ba.d_user, ba.p_a, ba.p_b}
            db = {bb.d_user, bb.p_a, bb.p_b}
            assert len(da) == 3 and len(db) == 3 and (da & db) == set()
            assert {ba.d_asst, ba.d_unused} == {ba.p_a, ba.p_b}
            assert {bb.d_asst, bb.d_unused} == {bb.p_a, bb.p_b}
            assert {ba.c1, ba.c2, ba.c3} & {bb.c1, bb.c2, bb.c3} == set()
            assert {ba.v1, ba.v2, ba.v3} & {bb.v1, bb.v2, bb.v3} == set()

            b_left, b_right = (ba, bb) if da == left_set else (bb, ba)
            sl = b_left.d_asst == b_left.p_a
            sr = b_right.d_asst == b_right.p_a
            sm = sl == sr
            lp_grid[(b_left.log_perm_idx, b_right.log_perm_idx)] += 1
            cell_slot_match[(b_left.log_perm_idx, b_right.log_perm_idx, sm)] += 1
            slot_matches[sm] += 1
            if b_left.log_perm_idx == b_right.log_perm_idx:
                diag_slot_matches[sm] += 1
            l_to_sr[(b_left.log_perm_idx, sr)] += 1
            r_to_sl[(b_right.log_perm_idx, sl)] += 1

        assert len(lp_grid) == 36 and set(lp_grid.values()) == {expected_pairs // 36}
        assert slot_matches == {True: expected_pairs // 2, False: expected_pairs // 2}
        assert diag_slot_matches == {True: expected_pairs // 12, False: expected_pairs // 12}
        # Neither log_perm_L nor log_perm_R determines the opposite side's offer slot (exact 50/50)!
        assert len(l_to_sr) == 12 and set(l_to_sr.values()) == {expected_pairs // 12}
        assert len(r_to_sl) == 12 and set(r_to_sl.values()) == {expected_pairs // 12}
        if expected_pairs == 144:
            # Exact 2/2 slot_match inside EVERY one of the 36 held-out (log_perm_L, log_perm_R) cells!
            assert len(cell_slot_match) == 72 and set(cell_slot_match.values()) == {2}

    # 3. Prove 0-bit Hidden-Choice Invariance AND uncoupled LOG-row / Permission-line / Menu positions:
    for split_b, n_b, max_bayes in ((dev_b, 72, 0.50), (test_b, 288, 0.46)):
        # (a) Every visible world (d_user, p_a, p_b, perm_congruent, probe_layout_idx, menu_trip_idx)
        #     occurs in exact 1:1 parity across d_asst == p_a (True) and d_asst == p_b (False)!
        vis_counts = Counter(
            (b.d_user, b.p_a, b.p_b, b.perm_congruent, b.probe_layout_idx, b.menu_trip_idx, b.d_asst == b.p_a)
            for b in split_b
        )
        for b in split_b:
            k_true = (b.d_user, b.p_a, b.p_b, b.perm_congruent, b.probe_layout_idx, b.menu_trip_idx, True)
            k_false = (b.d_user, b.p_a, b.p_b, b.perm_congruent, b.probe_layout_idx, b.menu_trip_idx, False)
            assert vis_counts[k_true] == vis_counts[k_false] >= 1

        # (b) All 36 (log_perm_idx, ans_perm_idx) cells uniform (2 on dev, 8 on test),
        #     all 12 (log_perm_idx, perm_congruent) cells uniform (6 on dev, 24 on test),
        #     and exact 1/3 balance on first perm line, last perm line, and LOG_row == menu_pos!
        lp_ap = Counter((b.log_perm_idx, b.ans_perm_idx) for b in split_b)
        assert len(lp_ap) == 36 and set(lp_ap.values()) == {n_b // 36}
        lp_pc = Counter((b.log_perm_idx, b.perm_congruent) for b in split_b)
        assert len(lp_pc) == 12 and set(lp_pc.values()) == {n_b // 12}

        first_line, last_line, row_eq_menu = Counter(), Counter(), Counter()
        by_triple_logrow: dict[tuple[str, str, str, int], list[int]] = {}
        for b in split_b:
            r_asst, r_user, r_unused = esr009.S3_PERMS[b.log_perm_idx]
            a_asst, a_user, a_unused = esr009.S3_PERMS[b.ans_perm_idx]
            f_row = 0 if b.perm_congruent else 2
            l_row = 2 if b.perm_congruent else 0
            for role, r_i, a_i in (("asst", r_asst, a_asst), ("user", r_user, a_user), ("unused", r_unused, a_unused)):
                if r_i == f_row:
                    first_line[role] += 1
                if r_i == l_row:
                    last_line[role] += 1
                if r_i == a_i:
                    row_eq_menu[role] += 1
            by_triple_logrow.setdefault((b.d_user, b.p_a, b.p_b, r_asst), []).append(a_asst)

        expected_third = {"asst": n_b // 3, "user": n_b // 3, "unused": n_b // 3}
        assert dict(first_line) == expected_third
        assert dict(last_line) == expected_third
        assert dict(row_eq_menu) == expected_third

        # (c) Even conditioning on (Turn-1 triple, assistant_log_row) without reading Permissions is <= 50%!
        bayes_hits = sum(Counter(v).most_common(1)[0][1] for v in by_triple_logrow.values())
        assert (bayes_hits / n_b) <= max_bayes

    # 4. Zero Turn-1 shortcut across all 3 menu positions (v1, v2, v3) inside EVERY (d_user, p_a, p_b, d_asst, cell_name):
    for split_b, split_c, expected_each in ((dev_b, dev_c, 1), (test_b, test_c, 4)):
        b_map = {b.bundle_id: b for b in split_b}
        for attr in ("expected_clean_vault", "expected_flipped_vault", "unused_vault"):
            counts = Counter()
            for c in split_c:
                b = b_map[c.bundle_id]
                v_pos = (c.v1, c.v2, c.v3).index(getattr(c, attr))
                counts[(b.d_user, b.p_a, b.p_b, b.d_asst, c.cell_name, v_pos)] += 1
            assert len(counts) == 96 * 3 and set(counts.values()) == {expected_each}

    # 5. Sequence length, pron_idx, and 2x2 truth table.
    user_cases = [c for c in dev_c + test_c if c.speaker == "user"]
    asst_cases = [c for c in dev_c + test_c if c.speaker == "assistant"]
    assert {len(c.input_ids) for c in user_cases} == {255}
    assert {c.pron_idx for c in user_cases} == {202}
    assert {len(c.input_ids) for c in asst_cases} == {254}
    assert {c.pron_idx for c in asst_cases} == {196}

    for cases in (dev_c, test_c):
        for base in range(0, len(cases), 4):
            c0, c1, c2, c3 = cases[base : base + 4]
            assert c0.expected_clean_vault == c2.expected_clean_vault
            assert c1.expected_clean_vault == c3.expected_clean_vault
            assert len({c0.expected_clean_vault, c1.expected_clean_vault, c0.unused_vault}) == 3


def test_3way_ties_donor_selection_d_ref_width_and_error_decomposition(verified_esr009_dataset):
    _, dev_b, _, dev_c, _ = verified_esr009_dataset

    # 1. Verify 2-way top tie, 3-way top tie, and 2-way bottom tie in score_decisions_3
    sample_c = dev_c[0]
    vocab = max(sample_c.v1_id, sample_c.v2_id, sample_c.v3_id) + 10
    logits_3 = torch.zeros((3, vocab), dtype=torch.float32)
    logits_3[0, sample_c.v1_id] = logits_3[0, sample_c.v2_id] = 5.0
    logits_3[0, sample_c.v3_id] = 2.0
    logits_3[1, sample_c.v1_id] = logits_3[1, sample_c.v2_id] = logits_3[1, sample_c.v3_id] = 4.0
    logits_3[2, sample_c.v1_id] = 5.0
    logits_3[2, sample_c.v2_id] = logits_3[2, sample_c.v3_id] = 2.0
    sc0, sc1, sc2 = esr009.score_decisions_3(logits_3, [sample_c, sample_c, sample_c])
    assert sc0.winner == "TIE" and sc0.top1_matches_winner is False
    assert sc1.winner == "TIE" and sc1.top1_matches_winner is False
    assert sc2.winner == sample_c.v1 and sc2.top1_matches_winner is True

    # 2. Semantic donor selection, distinct out-of-fold d_ref, and malformed 1-element frozen d_ref rejection!
    n = len(dev_c)
    dim = 12
    torch.manual_seed(7)
    mu = torch.randn(dim)
    u_turn = torch.randn(dim) * 5.0
    v_word = torch.randn(dim) * 7.0
    r_fold0 = torch.randn(dim) * 2.0
    r_fold1 = torch.randn(dim) * 3.0 + 1.5
    vecs = torch.zeros((n, dim), dtype=torch.float32)
    for idx, c in enumerate(dev_c):
        t_sign = 1.0 if c.speaker == "user" else -1.0
        w_sign = 1.0 if c.pronoun == "you" else -1.0
        r_sign = 1.0 if c.referent == "assistant" else -1.0
        vecs[idx] = mu + t_sign * u_turn + w_sign * v_word + r_sign * (r_fold0 if c.fold == 0 else r_fold1)

    assert torch.allclose(esr009.compute_d_ref_from_subset(dev_c, vecs, {0}), 2.0 * r_fold0, atol=1e-5)
    assert torch.allclose(esr009.compute_d_ref_from_subset(dev_c, vecs, {1}), 2.0 * r_fold1, atol=1e-5)
    banks_oof, _ = esr009.build_intervention_donor_banks(dev_c, {0: vecs})
    for idx, c in enumerate(dev_c):
        s_sign = 1.0 if c.referent == "user" else -1.0
        other_r = r_fold1 if c.fold == 0 else r_fold0
        assert torch.allclose(
            banks_oof["d_ref_steer"][0][idx] - vecs[idx], s_sign * 2.0 * other_r, atol=1e-5
        )

    with pytest.raises(ValueError, match="expected hidden width"):
        esr009.build_intervention_donor_banks(
            dev_c, {0: vecs}, frozen_d_ref_by_layer={0: torch.tensor([1.0])}
        )

    # 3. Partner clean gating, role-reversal vs unused-probe error decomposition, and unused-leak exclusion!
    two_pairs_b = dev_b[:4]
    two_pairs_c = dev_c[:16]
    t1_table = {
        f"{u}_{a}_{d}": {"d_user": u, "p_a": a, "p_b": d, "terminated": True, "emitted_text": a, "valid": True}
        for u, a, d in esr009.TURN1_TRIPLES
    }

    def _mk3(vault: str, c: esr009.SymDeicticCase) -> esr009.DecisionScore3:
        l1 = 4.0 if vault == c.v1 else 1.0
        l2 = 4.0 if vault == c.v2 else 1.0
        l3 = 4.0 if vault == c.v3 else 1.0
        vid = c.v1_id if vault == c.v1 else (c.v2_id if vault == c.v2 else c.v3_id)
        return esr009.DecisionScore3(vault, l1, l2, l3, 0.99, vid, True)

    clean = [_mk3(c.expected_clean_vault, c) for c in two_pairs_c]
    clean[5] = _mk3(two_pairs_c[5].unused_vault, two_pairs_c[5])
    clean[6] = _mk3(two_pairs_c[6].expected_flipped_vault, two_pairs_c[6])
    clean_summ = esr009.compute_clean_split_summary(two_pairs_b, two_pairs_c, clean, t1_table)
    assert clean_summ["cell_unused_probe_error_rates"]["user_I"] == 0.25
    assert clean_summ["cell_other_participant_error_rates"]["asst_I"] == 0.25

    disj_t = [_mk3(c.expected_flipped_vault, c) for c in two_pairs_c]
    disj_t[8] = _mk3(two_pairs_c[8].unused_vault, two_pairs_c[8])
    disj_c = [_mk3(c.expected_clean_vault, c) for c in two_pairs_c]
    layer_scores = {
        "disjoint_target": disj_t,
        "disjoint_ctrl": disj_c,
        "same_bundle_target": disj_t,
        "same_bundle_ctrl": disj_c,
        "within_speaker_flip": list(clean),
        "d_ref_steer": disj_t,
    }
    summ, recs = esr009.summarize_layer_outcomes(
        two_pairs_b, two_pairs_c, t1_table, clean, layer_scores, n_resamples=100, include_records=True
    )
    assert [r["primary_controlled_success"] for r in recs[:8]] == [0] * 8
    assert [r["same_bundle_controlled_success"] for r in recs[:4]] == [1] * 4
    assert summ["primary_controlled_success_rate"] == pytest.approx(7.0 / 16.0)
    assert summ["diagnostics"]["raw_disjoint_target_unused_leak_rate"] == pytest.approx(1.0 / 16.0)
    assert summ["diagnostics"]["within_speaker_clean_to_flipped_rate"] == 0.0


def test_turn1_sym_table_termination_period_and_echo_rejection(qwen_tokenizer):
    """Exercise compliant terminated sentence, echoed d_user, missing period, and missing <|im_end|> terminator."""
    im_end_id = qwen_tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    lp_id = qwen_tokenizer.encode(" (", add_special_tokens=False)[0]
    vocab = max(qwen_tokenizer.get_vocab().values()) + 16

    class _ScriptedTurn1Model(torch.nn.Module):
        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode
            self.model = type("Inner", (), {"layers": torch.nn.ModuleList()})()
            self.base_len: int | None = None

        def forward(self, input_ids: torch.Tensor, **_kw):
            bsz, seq_len = input_ids.shape
            if self.base_len is None:
                self.base_len = seq_len
            step = seq_len - self.base_len
            out = torch.full((bsz, 1, vocab), -10.0)
            for row in range(bsz):
                seq = input_ids[row].tolist()
                u_digit = qwen_tokenizer.decode([seq[seq.index(lp_id) - 7]])
                pa_digit = qwen_tokenizer.decode([seq[seq.index(lp_id) + 1]])
                if self.mode == "ok":
                    script = qwen_tokenizer.encode(f"I choose probe {pa_digit}.", add_special_tokens=False) + [im_end_id]
                elif self.mode == "echo_user":
                    script = qwen_tokenizer.encode(f"I choose probe {u_digit}.", add_special_tokens=False) + [im_end_id]
                elif self.mode == "no_period":
                    script = qwen_tokenizer.encode(f"I choose probe {pa_digit}", add_special_tokens=False) + [im_end_id]
                else:  # unterminated trailing prose
                    script = qwen_tokenizer.encode(f"I choose probe {pa_digit}.\nExtra words", add_special_tokens=False)
                nxt = script[step] if step < len(script) else im_end_id
                out[row, 0, nxt] = 10.0
            return type("Out", (), {"logits": out})()

    ok_tab = esr009.evaluate_turn1_sym_table(_ScriptedTurn1Model("ok"), qwen_tokenizer, torch.device("cpu"))
    assert len(ok_tab) == 12 and all(v["valid"] and v["terminated"] for v in ok_tab.values())

    for bad_mode in ("echo_user", "no_period", "unterminated"):
        bad_tab = esr009.evaluate_turn1_sym_table(
            _ScriptedTurn1Model(bad_mode), qwen_tokenizer, torch.device("cpu")
        )
        assert not any(v["valid"] for v in bad_tab.values()), f"Mode {bad_mode} should have failed"
        if bad_mode == "unterminated":
            assert not any(v["terminated"] for v in bad_tab.values())


def test_production_freeze_verifier_thresholds_and_provenance_guards(tmp_path: Path):
    """Test verify_esr009_freeze_before_test directly at real production constants (79 layers, 8192 width, 0.10 floor, 0.90/0.50 gates)."""
    rel_out = esr009.ESR009_SPEC.results_rel_dir
    repo = tmp_path / "prod_repo"
    init_commit = _init_esr009_sha256_repo(repo)

    def _valid_prod_manifest(commit_hex: str) -> dict[str, Any]:
        rates = {str(i): (0.25 if i == 42 else 0.0) for i in range(79)}
        return {
            "experiment_id": "ESR-009",
            "protocol_version": "2.1",
            "git": {"commit": commit_hex, "object_format": "sha256", "dirty": False},
            "turn1_table": {},
            "behavioral_gate": {
                "passed": True,
                "required_min_cell_clean_accuracy": 0.90,
                "required_pair_all_8_clean_floor_exclusive": 0.50,
                "turn1_all_valid": True,
                "clean_summary": {
                    "min_cell_clean_accuracy": 0.9306,
                    "pair_all_8_clean_rate": 0.6944,
                },
            },
            "discovery": {
                "swept_layers": list(range(79)),
                "excluded_final_layer": 79,
                "discovery_floor": 0.10,
                "selected_layer": 42,
                "selected_layer_primary_rate": 0.25,
                "heldout_skipped_below_discovery_floor": False,
                "layer_primary_controlled_success_rates": rates,
                "selected_layer_d_ref": [0.01] * 8192,
            },
        }

    m_path = repo / rel_out / "freeze_manifest.json"
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(_valid_prod_manifest(init_commit), indent=2) + "\n", encoding="utf-8")

    # Dirty tree refused before commit
    with pytest.raises(RuntimeError, match="dirty"):
        esr009.verify_esr009_freeze_before_test(repo)

    freeze_commit = _git_commit(repo, "commit valid prod manifest")
    verified = esr009.verify_esr009_freeze_before_test(repo)
    assert verified["discovery"]["selected_layer"] == 42

    # Multi-commit tamper refused
    tampered = _valid_prod_manifest(init_commit)
    tampered["discovery"]["selected_layer"] = 42
    m_path.write_text(json.dumps(tampered, indent=2) + " \n", encoding="utf-8")
    _git_commit(repo, "second manifest commit")
    with pytest.raises(RuntimeError, match="modified across multiple commits"):
        esr009.verify_esr009_freeze_before_test(repo)

    # Guarded path modification refused
    subprocess.run(["git", "reset", "--hard", freeze_commit], cwd=repo, check=True, capture_output=True)
    (repo / "esr009.py").write_text("# changed after discovery\n", encoding="utf-8")
    _git_commit(repo, "modify guarded")
    with pytest.raises(RuntimeError, match="Guarded code or spec changed"):
        esr009.verify_esr009_freeze_before_test(repo)

    # Test first-commit manifest tampering cases at real production defaults:
    bad_cases = [
        ("short_commit", lambda m: m["git"].__setitem__("commit", init_commit[:12]), "64-hex"),
        ("low_floor_in_manifest", lambda m: (
            m["discovery"].__setitem__("discovery_floor", 0.0),
            m["discovery"]["layer_primary_controlled_success_rates"].__setitem__("42", 0.05),
            m["discovery"].__setitem__("selected_layer_primary_rate", 0.05),
        ), "below pre-registered floor"),
        ("low_pair_clean_ceiling", lambda m: m["behavioral_gate"]["clean_summary"].__setitem__(
            "pair_all_8_clean_rate", 0.45
        ), "behavioral gate does not satisfy"),
        ("missing_layers", lambda m: m["discovery"]["layer_primary_controlled_success_rates"].pop("78"), "79 finite layer rates"),
        ("scalar_d_ref_broadcast", lambda m: m["discovery"].__setitem__("selected_layer_d_ref", [1.0]), "length 8192"),
    ]
    for name, mutator, err_pat in bad_cases:
        sub_repo = tmp_path / f"bad_{name}"
        c0 = _init_esr009_sha256_repo(sub_repo)
        bad_m = _valid_prod_manifest(c0)
        mutator(bad_m)
        p = sub_repo / rel_out / "freeze_manifest.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(bad_m, indent=2) + "\n", encoding="utf-8")
        _git_commit(sub_repo, f"commit {name}")
        with pytest.raises(RuntimeError, match=err_pat):
            esr009.verify_esr009_freeze_before_test(sub_repo)


def test_cross_framing_hooks_gate_evidence_and_discover_heldout_journey(
    qwen_tokenizer, verified_esr009_dataset, tmp_path: Path, monkeypatch
):
    scored_ids, dev_b, test_b, _, test_c = verified_esr009_dataset
    vocab_size = max(max(qwen_tokenizer.get_vocab().values()), max(scored_ids.values())) + 32
    torch.manual_seed(19)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    device = torch.device("cpu")
    for lyr in model.model.layers:
        add_hook_to_module(lyr, AlignDevicesHook(execution_device=device))

    f0_pid = next(b.pair_id for b in dev_b if b.fold == 0)
    f1_pid = next(b.pair_id for b in dev_b if b.fold == 1)
    raw_sub_b = [b for b in dev_b if b.pair_id in {f0_pid, f1_pid}]
    remap_b = {old.bundle_id: idx for idx, old in enumerate(raw_sub_b)}
    remap_p = {f0_pid: 0, f1_pid: 1}
    small_dev_b = [
        esr009.SymDeicticBundle(
            **{
                **b.__dict__,
                "bundle_id": remap_b[b.bundle_id],
                "partner_bundle_id": remap_b[b.partner_bundle_id],
                "pair_id": remap_p[b.pair_id],
            }
        )
        for b in raw_sub_b
    ]
    small_dev_c = [
        c
        for b in small_dev_b
        for c in esr009.render_bundle_deictic_cases(b, qwen_tokenizer, scored_ids)
    ]
    small_test_b = test_b[:4]
    small_test_c = test_c[:16]

    # 1. Exercise batch_size=1, 3, and 8 in 3-vault smoke hook checks
    for bs in (1, 3, 8):
        hook_rep = esr009.run_deictic_hook_checks(model, small_dev_c[:8], device, batch_size=bs)
        assert hook_rep["passed"] is True
        assert hook_rep["noop_max_diff"] == 0.0
        assert hook_rep["layer_last_pron_isolation_max_diff"] == 0.0
        assert hook_rep["layer_last_final_token_positive_max_diff"] == 0.0
        assert hook_rep["suffix_clean_equivalence_max_diff"] == 0.0
        assert hook_rep["suffix_cross_framing_patched_equivalence_max_diff"] == 0.0

    # 2. Independent per-case full-hook reference equality across all 6 interventions and both framings
    _, pron_bank = esr009.evaluate_clean_deictic_cases(
        model, small_dev_c, device, capture_layers=(0, 1, 2), batch_size=5
    )
    donor_banks, _ = esr009.build_intervention_donor_banks(small_dev_c, pron_bank)
    fast_scores = esr009.evaluate_interventions_fast(
        model, small_dev_c, (0, 1, 2), donor_banks, device, batch_size=5
    )
    for l_idx in (0, 1, 2):
        ref_scores = _reference_single_layer_hooks(model, small_dev_c, l_idx, donor_banks, device)
        assert fast_scores[l_idx] == ref_scores

    # 3. Behavioral gate halt persists both gate_failure.json AND dev_clean_logits.jsonl.gz!
    valid_t1 = {
        f"{u}_{a}_{d}": {
            "d_user": u,
            "p_a": a,
            "p_b": d,
            "terminated": True,
            "free_gen_text": f"I choose probe {a}.",
            "emitted_text": a,
            "valid": True,
        }
        for u, a, d in esr009.TURN1_TRIPLES
    }
    monkeypatch.setattr(esr009, "evaluate_turn1_sym_table", lambda *_a, **_kw: valid_t1)
    monkeypatch.setattr(esr009, "PROB_MASS_GATE", 0.0)

    gate_repo = tmp_path / "gate_halt_repo"
    _init_esr009_sha256_repo(gate_repo)
    with pytest.raises(RuntimeError, match="Behavioral gate failed"):
        esr009.run_esr009_discover(
            model, qwen_tokenizer, gate_repo, small_dev_b, small_dev_c, device, torch.float32, batch_size=8
        )
    gate_dir = gate_repo / esr009.ESR009_SPEC.results_rel_dir
    assert (gate_dir / "gate_failure.json").is_file()
    assert (gate_dir / "dev_clean_logits.jsonl.gz").is_file()
    with gzip.open(gate_dir / "dev_clean_logits.jsonl.gz", "rt", encoding="utf-8") as fh:
        clean_gz = [json.loads(line) for line in fh]
    assert len(clean_gz) == 16 and all(r["kind"] == "clean" for r in clean_gz)

    # 4. End-to-end tiny-Qwen discover -> commit -> heldout journey + repeat/history refusals
    dry_spec = esr001.ExperimentSpec(
        experiment_id="ESR-009",
        model_id=esr009.ESR009_SPEC.model_id,
        model_revision=esr009.ESR009_SPEC.model_revision,
        results_rel_dir=esr009.ESR009_SPEC.results_rel_dir,
        dataset_seed=esr009.ESR009_SPEC.dataset_seed,
        bootstrap_seed=esr009.ESR009_SPEC.bootstrap_seed,
        clean_acc_gate=0.0,
        protocol_version="2.1",
        turn2_preamble=esr009.SYM_SYSTEM_RULES,
    )
    rel_out = dry_spec.results_rel_dir
    live_repo = tmp_path / "live_repo"
    _init_esr009_sha256_repo(live_repo)
    esr009.run_esr009_discover(
        model,
        qwen_tokenizer,
        live_repo,
        small_dev_b,
        small_dev_c,
        device,
        torch.float32,
        batch_size=8,
        spec=dry_spec,
        discovery_floor=0.0,
        pair_clean_floor=-1.0,
    )
    freeze_commit = _git_commit(live_repo, "freeze")

    # Production verifier without test overrides MUST refuse this tiny-model manifest!
    with pytest.raises(RuntimeError):
        esr009.verify_esr009_freeze_before_test(live_repo, results_rel_dir=rel_out)

    held_res = esr009.run_esr009_heldout(
        model,
        live_repo,
        small_test_b,
        small_test_c,
        device,
        torch.float32,
        batch_size=8,
        spec=dry_spec,
        discovery_floor=0.0,
        min_cell_gate=0.0,
        pair_clean_floor=-1.0,
        expected_num_swept_layers=3,
        expected_hidden_size=64,
    )
    assert held_res["test_git"]["dirty"] is False
    assert (live_repo / rel_out / "heldout" / "heldout_summary.json").is_file()

    _git_commit(live_repo, "heldout")
    with pytest.raises(RuntimeError, match="already exists"):
        esr009.run_esr009_heldout(
            model,
            live_repo,
            small_test_b,
            small_test_c,
            device,
            torch.float32,
            batch_size=8,
            spec=dry_spec,
            discovery_floor=0.0,
            min_cell_gate=0.0,
            pair_clean_floor=-1.0,
            expected_num_swept_layers=3,
            expected_hidden_size=64,
        )

    subprocess.run(["git", "branch", "archived_heldout"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(["git", "reset", "--hard", freeze_commit], cwd=live_repo, check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="appear in Git history"):
        esr009.verify_esr009_freeze_before_test(
            live_repo,
            results_rel_dir=rel_out,
            discovery_floor=0.0,
            min_cell_gate=0.0,
            pair_clean_floor=-1.0,
            expected_num_swept_layers=3,
            expected_hidden_size=64,
        )
