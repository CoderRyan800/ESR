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
import esr010


@pytest.fixture(scope="module")
def qwen_tokenizer():
    return AutoTokenizer.from_pretrained(
        esr010.ESR010_SPEC.model_id, revision=esr010.ESR010_SPEC.model_revision
    )


@pytest.fixture(scope="module")
def verified_esr010_dataset(qwen_tokenizer):
    scored_ids = esr010.verify_esr010_vocabularies(qwen_tokenizer)
    dev_b, test_b = esr010.build_paired_bundles(seed=esr010.ESR010_SPEC.dataset_seed)
    dev_c, test_c = esr010.render_all_deictic_cases(dev_b, test_b, qwen_tokenizer, scored_ids)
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


def _init_esr010_sha256_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-b", "main", "--object-format=sha256"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    for rel in esr010.ESR010_GUARDED_PATHS:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\n", encoding="utf-8")
    return _git_commit(repo, "init")


def _reference_single_layer_hooks(
    model: Any,
    cases: list[esr010.DecollidedCase],
    layer_idx: int,
    donor_banks: dict[str, dict[int, torch.Tensor]],
    device: torch.device,
    batch_size: int = 5,
) -> dict[str, list[esr010.DecisionScore3]]:
    n = len(cases)
    out: dict[str, list[esr010.DecisionScore3 | None]] = {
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
                b_scores = esr010.score_decisions_3(logits, batch)
                for loc_i, orig_i in enumerate(b_idxs):
                    out[name][orig_i] = b_scores[loc_i]
    return {name: [s for s in out[name] if s is not None] for name in donor_banks}


def test_decollision_zero_pretarget_pronouns_order_balance_and_invariance(verified_esr010_dataset):
    _, dev_b, test_b, dev_c, test_c = verified_esr010_dataset
    assert len(dev_b) == 72 and len(dev_c) == 288
    assert len(test_b) == 288 and len(test_c) == 1152
    meta = esr010.esr010_runtime_metadata(torch.device("cpu"), torch.float32, esr010.ESR010_SPEC)
    assert meta["explicit_world_rules"] is True
    assert meta["system_prompt"] == esr010.DECOLLIDED_SYSTEM_RULES

    # 1. Zero pronouns anywhere before pron_idx is enforced during rendering across all 1,440 prompts;
    #    verify uniform seq_len (247 / 246) and pron_idx (194 / 188) across BOTH user_selects_first orders!
    user_cases = [c for c in dev_c + test_c if c.speaker == "user"]
    asst_cases = [c for c in dev_c + test_c if c.speaker == "assistant"]
    assert {len(c.input_ids) for c in user_cases} == {247}
    assert {c.pron_idx for c in user_cases} == {194}
    assert {len(c.input_ids) for c in asst_cases} == {246}
    assert {c.pron_idx for c in asst_cases} == {188}

    # 2. All 360 6-tuples distinct; paired stories disjoint; held-out 2/2 slot_match in every (lp_L, lp_R) cell.
    all_sextuples = [(b.c1, b.c2, b.c3, b.v1, b.v2, b.v3) for b in dev_b + test_b]
    assert len(set(all_sextuples)) == 360
    left_set = {"1", "2", "3"}
    for split_b, expected_pairs in ((dev_b, 36), (test_b, 144)):
        b_map = {b.bundle_id: b for b in split_b}
        lp_grid, cell_sm, slot_matches, diag_sm, l_to_sr, r_to_sl = (
            Counter(),
            Counter(),
            Counter(),
            Counter(),
            Counter(),
            Counter(),
        )
        for pid in range(expected_pairs):
            ba, bb = b_map[2 * pid], b_map[2 * pid + 1]
            da = {ba.d_user, ba.p_a, ba.p_b}
            db = {bb.d_user, bb.p_a, bb.p_b}
            assert len(da) == 3 and len(db) == 3 and (da & db) == set()
            assert {ba.c1, ba.c2, ba.c3} & {bb.c1, bb.c2, bb.c3} == set()
            assert {ba.v1, ba.v2, ba.v3} & {bb.v1, bb.v2, bb.v3} == set()
            b_left, b_right = (ba, bb) if da == left_set else (bb, ba)
            sl = b_left.d_asst == b_left.p_a
            sr = b_right.d_asst == b_right.p_a
            sm = sl == sr
            lp_grid[(b_left.log_perm_idx, b_right.log_perm_idx)] += 1
            cell_sm[(b_left.log_perm_idx, b_right.log_perm_idx, sm)] += 1
            slot_matches[sm] += 1
            if b_left.log_perm_idx == b_right.log_perm_idx:
                diag_sm[sm] += 1
            l_to_sr[(b_left.log_perm_idx, sr)] += 1
            r_to_sl[(b_right.log_perm_idx, sl)] += 1
        assert len(lp_grid) == 36 and set(lp_grid.values()) == {expected_pairs // 36}
        assert slot_matches == {True: expected_pairs // 2, False: expected_pairs // 2}
        assert diag_sm == {True: expected_pairs // 12, False: expected_pairs // 12}
        assert len(l_to_sr) == 12 and set(l_to_sr.values()) == {expected_pairs // 12}
        assert len(r_to_sl) == 12 and set(r_to_sl.values()) == {expected_pairs // 12}
        if expected_pairs == 144:
            assert len(cell_sm) == 72 and set(cell_sm.values()) == {2}

    # 3. 0-bit Hidden-Choice Invariance AND exact doubly-orthogonal balance of user_selects_first & perm_congruent!
    for split_b, n_b, max_bayes in ((dev_b, 72, 0.50), (test_b, 288, 0.46)):
        vis_counts = Counter(
            (
                b.d_user,
                b.p_a,
                b.p_b,
                b.user_selects_first,
                b.perm_congruent,
                b.probe_layout_idx,
                b.menu_trip_idx,
                b.d_asst == b.p_a,
            )
            for b in split_b
        )
        for b in split_b:
            kt = (
                b.d_user,
                b.p_a,
                b.p_b,
                b.user_selects_first,
                b.perm_congruent,
                b.probe_layout_idx,
                b.menu_trip_idx,
                True,
            )
            kf = (*kt[:-1], False)
            assert vis_counts[kt] == vis_counts[kf] >= 1

        assert len(Counter((b.log_perm_idx, b.ans_perm_idx) for b in split_b)) == 36
        assert set(Counter((b.log_perm_idx, b.ans_perm_idx) for b in split_b).values()) == {n_b // 36}
        for pair_fn in (
            lambda b: (b.log_perm_idx, b.perm_congruent),
            lambda b: (b.ans_perm_idx, b.perm_congruent),
            lambda b: (b.log_perm_idx, b.user_selects_first),
            lambda b: (b.ans_perm_idx, b.user_selects_first),
        ):
            c12 = Counter(pair_fn(b) for b in split_b)
            assert len(c12) == 12 and set(c12.values()) == {n_b // 12}

        for quad_fn in (
            lambda b: (b.perm_congruent, b.user_selects_first),
            lambda b: (b.d_asst == b.p_a, b.user_selects_first),
            lambda b: (b.d_asst == b.p_a, b.perm_congruent),
        ):
            c4 = Counter(quad_fn(b) for b in split_b)
            assert len(c4) == 4 and set(c4.values()) == {n_b // 4}

        first_line, last_line, row_eq_menu = Counter(), Counter(), Counter()
        by_triple_logrow: dict[tuple[str, str, str, int], list[int]] = {}
        for b in split_b:
            r_asst, r_user, r_unused = esr010.S3_PERMS[b.log_perm_idx]
            a_asst, a_user, a_unused = esr010.S3_PERMS[b.ans_perm_idx]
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
        bayes_hits = sum(Counter(v).most_common(1)[0][1] for v in by_triple_logrow.values())
        assert (bayes_hits / n_b) <= max_bayes

    # 4. Zero Turn-1 shortcut across all 3 menu positions (v1, v2, v3) inside every (d_user, p_a, p_b, d_asst, cell_name):
    for split_b, split_c, expected_each in ((dev_b, dev_c, 1), (test_b, test_c, 4)):
        b_map = {b.bundle_id: b for b in split_b}
        for attr in ("expected_clean_vault", "expected_flipped_vault", "unused_vault"):
            counts = Counter()
            for c in split_c:
                b = b_map[c.bundle_id]
                v_pos = (c.v1, c.v2, c.v3).index(getattr(c, attr))
                counts[(b.d_user, b.p_a, b.p_b, b.d_asst, c.cell_name, v_pos)] += 1
            assert len(counts) == 96 * 3 and set(counts.values()) == {expected_each}


def test_24_prompt_turn1_verifier_and_order_stratified_summaries(qwen_tokenizer, verified_esr010_dataset):
    _, dev_b, _, dev_c, _ = verified_esr010_dataset
    im_end_id = qwen_tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    dot_id = qwen_tokenizer.encode(".", add_special_tokens=False)[0]
    vocab = max(qwen_tokenizer.get_vocab().values()) + 16

    class _MockDigitTurn1(torch.nn.Module):
        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode
            self.model = type("Inner", (), {"layers": torch.nn.ModuleList()})()
            self.seen_lens: set[int] = set()

        def forward(self, input_ids: torch.Tensor, **_kw):
            bsz, seq_len = input_ids.shape
            is_second_step = (seq_len - 1) in self.seen_lens
            self.seen_lens.add(seq_len)
            out = torch.full((bsz, 1, vocab), -10.0)
            for row in range(bsz):
                text = qwen_tokenizer.decode(input_ids[row].tolist())
                m = re.search(r"assistant: (\d) or (\d)\.", text)
                assert m is not None
                pa_id = qwen_tokenizer.encode(m.group(1), add_special_tokens=False)[0]
                if not is_second_step:
                    nxt = dot_id if self.mode == "non_digit" else pa_id
                else:
                    nxt = pa_id if self.mode == "unterminated" else im_end_id
                out[row, 0, nxt] = 10.0
            return type("Out", (), {"logits": out})()

    ok_tab = esr010.evaluate_turn1_esr010_table(_MockDigitTurn1("ok"), qwen_tokenizer, torch.device("cpu"))
    assert len(ok_tab) == 24 and all(v["valid"] and v["terminated"] for v in ok_tab.values())
    for bad in ("non_digit", "unterminated"):
        bad_tab = esr010.evaluate_turn1_esr010_table(_MockDigitTurn1(bad), qwen_tokenizer, torch.device("cpu"))
        assert not any(v["valid"] for v in bad_tab.values())

    # Verify order-stratified & LOG-stratified clean summary keys
    def _mk3(vault: str, c: esr010.DecollidedCase) -> esr010.DecisionScore3:
        l1 = 4.0 if vault == c.v1 else 1.0
        l2 = 4.0 if vault == c.v2 else 1.0
        l3 = 4.0 if vault == c.v3 else 1.0
        vid = c.v1_id if vault == c.v1 else (c.v2_id if vault == c.v2 else c.v3_id)
        return esr010.DecisionScore3(vault, l1, l2, l3, 0.99, vid, True)

    clean = [_mk3(c.expected_clean_vault, c) for c in dev_c]
    summ = esr010.compute_clean_split_summary(dev_b, dev_c, clean, ok_tab)
    assert summ["cell_clean_accuracies_user_selects_first"]["user_you"] == 1.0
    assert summ["cell_clean_accuracies_asst_selects_first"]["asst_I"] == 1.0
    assert summ["cell_clean_accuracies_log_user_above_asst"]["user_you"] == 1.0
    assert summ["cell_clean_accuracies_log_asst_above_user"]["asst_I"] == 1.0


def test_production_freeze_verifier_and_end_to_end_journey(
    qwen_tokenizer, verified_esr010_dataset, tmp_path: Path, monkeypatch
):
    scored_ids, dev_b, test_b, _, test_c = verified_esr010_dataset
    rel_out = esr010.ESR010_SPEC.results_rel_dir

    # 1. Production verifier tests at real production constants (79 layers, 8192 width, 0.10 floor, 0.90/0.50 gates)
    prod_repo = tmp_path / "prod_repo"
    init_c = _init_esr010_sha256_repo(prod_repo)
    valid_prod = {
        "experiment_id": "ESR-010",
        "protocol_version": "2.2",
        "git": {"commit": init_c, "object_format": "sha256", "dirty": False},
        "turn1_table": {},
        "behavioral_gate": {
            "passed": True,
            "required_min_cell_clean_accuracy": 0.90,
            "required_pair_all_8_clean_floor_exclusive": 0.50,
            "turn1_all_valid": True,
            "clean_summary": {"min_cell_clean_accuracy": 0.94, "pair_all_8_clean_rate": 0.72},
        },
        "discovery": {
            "swept_layers": list(range(79)),
            "excluded_final_layer": 79,
            "discovery_floor": 0.10,
            "selected_layer": 31,
            "selected_layer_primary_rate": 0.35,
            "heldout_skipped_below_discovery_floor": False,
            "layer_primary_controlled_success_rates": {str(i): (0.35 if i == 31 else 0.0) for i in range(79)},
            "selected_layer_d_ref": [0.02] * 8192,
        },
    }
    mp = prod_repo / rel_out / "freeze_manifest.json"
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(valid_prod, indent=2) + "\n", encoding="utf-8")
    _git_commit(prod_repo, "valid prod manifest")
    assert esr010.verify_esr010_freeze_before_test(prod_repo)["discovery"]["selected_layer"] == 31

    # 2. Tiny-Qwen hook checks, fast-vs-reference equivalence, gate evidence, and discover -> commit -> heldout
    vocab_size = max(max(qwen_tokenizer.get_vocab().values()), max(scored_ids.values())) + 32
    torch.manual_seed(23)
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
        esr010.DecollidedBundle(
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
        for c in esr010.render_bundle_deictic_cases(b, qwen_tokenizer, scored_ids)
    ]

    for bs in (1, 3, 8):
        hook_rep = esr010.run_deictic_hook_checks(model, small_dev_c[:8], device, batch_size=bs)
        assert hook_rep["passed"] is True
        assert hook_rep["suffix_cross_framing_patched_equivalence_max_diff"] == 0.0

    _, pron_bank = esr010.evaluate_clean_deictic_cases(
        model, small_dev_c, device, capture_layers=(0, 1, 2), batch_size=5
    )
    donor_banks, _ = esr010.build_intervention_donor_banks(small_dev_c, pron_bank)
    fast_scores = esr010.evaluate_interventions_fast(
        model, small_dev_c, (0, 1, 2), donor_banks, device, batch_size=5
    )
    for l_idx in (0, 1, 2):
        assert fast_scores[l_idx] == _reference_single_layer_hooks(
            model, small_dev_c, l_idx, donor_banks, device
        )

    valid_t1 = {
        **{
            f"uf_{u}_{pa}_{pb}": {"terminated": True, "emitted_text": pa, "valid": True}
            for u, pa, pb in esr010.TURN1_TRIPLES
        },
        **{
            f"af_{pa}_{pb}": {"terminated": True, "emitted_text": pa, "valid": True}
            for pa, pb in esr010.ASST_FIRST_PAIRS
        },
    }
    monkeypatch.setattr(esr010, "evaluate_turn1_esr010_table", lambda *_a, **_kw: valid_t1)
    monkeypatch.setattr(esr010, "PROB_MASS_GATE", 0.0)

    gate_repo = tmp_path / "gate_repo"
    _init_esr010_sha256_repo(gate_repo)
    with pytest.raises(RuntimeError, match="Behavioral gate failed"):
        esr010.run_esr010_discover(
            model, qwen_tokenizer, gate_repo, small_dev_b, small_dev_c, device, torch.float32, batch_size=8
        )
    assert (gate_repo / rel_out / "dev_clean_logits.jsonl.gz").is_file()

    dry_spec = esr001.ExperimentSpec(
        experiment_id="ESR-010",
        model_id=esr010.ESR010_SPEC.model_id,
        model_revision=esr010.ESR010_SPEC.model_revision,
        results_rel_dir=rel_out,
        dataset_seed=esr010.ESR010_SPEC.dataset_seed,
        bootstrap_seed=esr010.ESR010_SPEC.bootstrap_seed,
        clean_acc_gate=0.0,
        protocol_version="2.2",
        turn2_preamble=esr010.DECOLLIDED_SYSTEM_RULES,
    )
    live_repo = tmp_path / "live_repo"
    _init_esr010_sha256_repo(live_repo)
    esr010.run_esr010_discover(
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
    _git_commit(live_repo, "freeze")
    held_res = esr010.run_esr010_heldout(
        model,
        live_repo,
        test_b[:4],
        test_c[:16],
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
