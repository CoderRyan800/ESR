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


def test_paired_disjointness_zero_turn1_shortcut_and_neutral_rules(verified_esr009_dataset):
    _, dev_b, test_b, dev_c, test_c = verified_esr009_dataset
    assert len(dev_b) == 72 and len(dev_c) == 288
    assert len(test_b) == 288 and len(test_c) == 1152
    assert esr001.runtime_metadata(torch.device("cpu"), torch.float32, esr009.ESR009_SPEC)[
        "explicit_world_rules"
    ] is True

    # 1. Neutral third-person system rules contain ZERO occurrences of I/my/you/your.
    assert (
        re.search(r"\b(?:i|my|mine|myself|you|your|yours|yourself)\b", esr009.SYM_SYSTEM_RULES, re.I)
        is None
    )

    # 2. All 360 6-tuples distinct; paired stories share zero digits, channels, or vaults;
    #    partner (log_perm_L, log_perm_R) covers all 36 cells uniformly; and slot_match is exact 50/50!
    all_sextuples = [(b.c1, b.c2, b.c3, b.v1, b.v2, b.v3) for b in dev_b + test_b]
    assert len(set(all_sextuples)) == 360

    left_set = {"1", "2", "3"}
    for split_b, expected_pairs in ((dev_b, 36), (test_b, 144)):
        b_map = {b.bundle_id: b for b in split_b}
        lp_grid = Counter()
        slot_matches = Counter()
        diag_slot_matches = Counter()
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
            lp_grid[(b_left.log_perm_idx, b_right.log_perm_idx)] += 1
            sm = (ba.d_asst == ba.p_a) == (bb.d_asst == bb.p_a)
            slot_matches[sm] += 1
            if b_left.log_perm_idx == b_right.log_perm_idx:
                diag_slot_matches[sm] += 1

        assert len(lp_grid) == 36 and set(lp_grid.values()) == {expected_pairs // 36}
        assert slot_matches == {True: expected_pairs // 2, False: expected_pairs // 2}
        assert diag_slot_matches == {True: expected_pairs // 12, False: expected_pairs // 12}

    # 3. Prove ZERO Turn-1 lookup shortcut across all 3 vault positions (v1, v2, v3) on BOTH dev and held-out:
    #    Within EVERY (d_user, p_a, p_b, d_asst, cell_name) stratum (96 strata), clean, flipped, and unused
    #    vaults each hit slot 0, 1, 2 exact 1/3 each ({0: 1, 1: 1, 2: 1} on dev; {0: 4, 1: 4, 2: 4} on held-out).
    for split_b, split_c, expected_each in ((dev_b, dev_c, 1), (test_b, test_c, 4)):
        b_map = {b.bundle_id: b for b in split_b}
        for attr in ("expected_clean_vault", "expected_flipped_vault", "unused_vault"):
            counts = Counter()
            for c in split_c:
                b = b_map[c.bundle_id]
                v_pos = (c.v1, c.v2, c.v3).index(getattr(c, attr))
                counts[(b.d_user, b.p_a, b.p_b, b.d_asst, c.cell_name, v_pos)] += 1
            assert len(counts) == 96 * 3 and set(counts.values()) == {expected_each}

    # 4. Global & per-triple factorial balance, plus sequence length / pron_idx / 2x2 truth table.
    assert Counter(b.fold for b in dev_b) == {0: 36, 1: 36}
    assert Counter((b.d_asst == b.p_a, b.perm_congruent) for b in dev_b) == {
        (True, True): 18,
        (True, False): 18,
        (False, True): 18,
        (False, False): 18,
    }
    for triple in esr009.TURN1_TRIPLES:
        sub_dev = [b for b in dev_b if (b.d_user, b.p_a, b.p_b) == triple]
        assert len(sub_dev) == 6
        assert Counter(b.d_asst == b.p_a for b in sub_dev) == {True: 3, False: 3}
        assert Counter(b.perm_congruent for b in sub_dev) == {True: 3, False: 3}
        assert set(b.log_perm_idx for b in sub_dev) == set(range(6))
        assert set(b.ans_perm_idx for b in sub_dev) == set(range(6))

        sub_test = [b for b in test_b if (b.d_user, b.p_a, b.p_b) == triple]
        assert len(sub_test) == 24
        t24 = Counter((b.d_asst == b.p_a, b.perm_congruent, b.ans_perm_idx) for b in sub_test)
        assert len(t24) == 24 and set(t24.values()) == {1}

    test_144 = Counter(
        (b.d_asst == b.p_a, b.perm_congruent, b.log_perm_idx, b.ans_perm_idx) for b in test_b
    )
    assert len(test_144) == 144 and set(test_144.values()) == {2}

    user_cases = [c for c in dev_c + test_c if c.speaker == "user"]
    asst_cases = [c for c in dev_c + test_c if c.speaker == "assistant"]
    assert {len(c.input_ids) for c in user_cases} == {243}
    assert {c.pron_idx for c in user_cases} == {190}
    assert {len(c.input_ids) for c in asst_cases} == {242}
    assert {c.pron_idx for c in asst_cases} == {184}

    for cases in (dev_c, test_c):
        for base in range(0, len(cases), 4):
            c0, c1, c2, c3 = cases[base : base + 4]
            assert (c0.cell_name, c1.cell_name, c2.cell_name, c3.cell_name) == (
                "user_you",
                "user_I",
                "asst_I",
                "asst_you",
            )
            assert c0.expected_clean_vault == c2.expected_clean_vault
            assert c1.expected_clean_vault == c3.expected_clean_vault
            assert len({c0.expected_clean_vault, c1.expected_clean_vault, c0.unused_vault}) == 3
            assert {c0.expected_clean_vault, c1.expected_clean_vault, c0.unused_vault} == {
                c0.v1,
                c0.v2,
                c0.v3,
            }


def test_3way_tie_handling_donor_selection_and_error_decomposition(verified_esr009_dataset):
    _, dev_b, _, dev_c, _ = verified_esr009_dataset

    # 1. Verify 3-candidate tie handling in score_decisions_3
    sample_c = dev_c[0]
    vocab = max(sample_c.v1_id, sample_c.v2_id, sample_c.v3_id) + 10
    tied_top = torch.zeros((1, vocab), dtype=torch.float32)
    tied_top[0, sample_c.v1_id] = 5.0
    tied_top[0, sample_c.v2_id] = 5.0
    tied_top[0, sample_c.v3_id] = 2.0
    tied_bottom = torch.zeros((1, vocab), dtype=torch.float32)
    tied_bottom[0, sample_c.v1_id] = 5.0
    tied_bottom[0, sample_c.v2_id] = 2.0
    tied_bottom[0, sample_c.v3_id] = 2.0  # non-max tie must still elect unique max v1!
    sc_tie = esr009.score_decisions_3(tied_top, [sample_c])[0]
    sc_win = esr009.score_decisions_3(tied_bottom, [sample_c])[0]
    assert sc_tie.winner == "TIE" and sc_tie.top1_matches_winner is False
    assert sc_win.winner == sample_c.v1 and sc_win.top1_matches_winner is True

    # 2. Semantic donor selection & distinct out-of-fold d_ref verification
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
        r_vec = r_fold0 if c.fold == 0 else r_fold1
        vecs[idx] = mu + t_sign * u_turn + w_sign * v_word + r_sign * r_vec

    assert torch.allclose(esr009.compute_d_ref_from_subset(dev_c, vecs, {0}), 2.0 * r_fold0, atol=1e-5)
    assert torch.allclose(esr009.compute_d_ref_from_subset(dev_c, vecs, {1}), 2.0 * r_fold1, atol=1e-5)
    banks_oof, _ = esr009.build_intervention_donor_banks(dev_c, {0: vecs})
    for idx, c in enumerate(dev_c):
        s_sign = 1.0 if c.referent == "user" else -1.0
        other_r = r_fold1 if c.fold == 0 else r_fold0
        assert torch.allclose(
            banks_oof["d_ref_steer"][0][idx] - vecs[idx], s_sign * 2.0 * other_r, atol=1e-5
        )

    id_vecs = torch.eye(n, dtype=torch.float32)
    id_banks, _ = esr009.build_intervention_donor_banks(dev_c, {0: id_vecs})
    for idx, c in enumerate(dev_c):
        dt = dev_c[int(torch.argmax(id_banks["disjoint_target"][0][idx]).item())]
        dc = dev_c[int(torch.argmax(id_banks["disjoint_ctrl"][0][idx]).item())]
        st = dev_c[int(torch.argmax(id_banks["same_bundle_target"][0][idx]).item())]
        sc = dev_c[int(torch.argmax(id_banks["same_bundle_ctrl"][0][idx]).item())]
        wf = dev_c[int(torch.argmax(id_banks["within_speaker_flip"][0][idx]).item())]
        assert dt.bundle_id == c.partner_bundle_id and dt.speaker != c.speaker and dt.pronoun == c.pronoun
        assert dc.bundle_id == c.partner_bundle_id and dc.speaker != c.speaker and dc.referent == c.referent
        assert st.bundle_id == c.bundle_id and st.speaker != c.speaker and st.pronoun == c.pronoun
        assert sc.bundle_id == c.bundle_id and sc.speaker != c.speaker and sc.referent == c.referent
        assert wf.bundle_id == c.bundle_id and wf.speaker == c.speaker and wf.pronoun != c.pronoun

    # 3. Partner clean gating, role-reversal vs unused-probe error decomposition, and unused-leak exclusion!
    two_pairs_b = dev_b[:4]
    two_pairs_c = dev_c[:16]
    t1_table = {
        f"{u}_{a}_{d}": {"d_user": u, "p_a": a, "p_b": d, "top1_id": 16, "emitted_text": a, "valid": True}
        for u, a, d in esr009.TURN1_TRIPLES
    }

    def _mk3(vault: str, c: esr009.SymDeicticCase) -> esr009.DecisionScore3:
        if vault == "TIE":
            return esr009.DecisionScore3("TIE", 4.0, 4.0, 1.0, 0.99, c.v1_id, False)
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
    within_inert = list(clean)
    layer_scores = {
        "disjoint_target": disj_t,
        "disjoint_ctrl": disj_c,
        "same_bundle_target": disj_t,
        "same_bundle_ctrl": disj_c,
        "within_speaker_flip": within_inert,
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


def test_turn1_sym_table_free_generation_and_branching_agreement(qwen_tokenizer):
    """Directly exercise evaluate_turn1_sym_table on both compliant and non-compliant mocked token rollouts."""
    im_end_id = qwen_tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]
    i_id = qwen_tokenizer.encode("I", add_special_tokens=False)[0]
    ch_id = qwen_tokenizer.encode(" choose", add_special_tokens=False)[0]
    pr_id = qwen_tokenizer.encode(" probe", add_special_tokens=False)[0]
    sp_id = qwen_tokenizer.encode(" ", add_special_tokens=False)[0]
    dot_id = qwen_tokenizer.encode(".", add_special_tokens=False)[0]
    lp_id = qwen_tokenizer.encode(" (", add_special_tokens=False)[0]
    vocab = max(qwen_tokenizer.get_vocab().values()) + 16

    class _MockTurn1Model(torch.nn.Module):
        def __init__(self, mismatch_first: bool = False):
            super().__init__()
            self.mismatch_first = mismatch_first
            self.model = type("Inner", (), {"layers": torch.nn.ModuleList()})()

        def forward(self, input_ids: torch.Tensor, **_kw):
            bsz = input_ids.shape[0]
            out = torch.full((bsz, 1, vocab), -10.0)
            for row in range(bsz):
                seq = input_ids[row].tolist()
                lp_pos = seq.index(lp_id)
                pa_id = seq[lp_pos + 1]
                pb_id = seq[lp_pos + 4]
                last = seq[-1]
                if last == i_id:
                    nxt = ch_id
                elif last == ch_id:
                    nxt = pr_id
                elif last == pr_id:
                    nxt = sp_id
                elif last == sp_id:
                    # Distinguish prefill call (seq[-5:] is "\n", "I", " choose", " probe", " ") vs rollout if mismatch_first
                    nxt = (pb_id if (self.mismatch_first and row == 0 and bsz == 12 and len(seq) < 92) else pa_id)
                elif last in (pa_id, pb_id):
                    nxt = dot_id
                elif last == dot_id:
                    nxt = im_end_id
                else:
                    nxt = i_id
                out[row, 0, nxt] = 10.0
            return type("Out", (), {"logits": out})()

    ok_table = esr009.evaluate_turn1_sym_table(_MockTurn1Model(False), qwen_tokenizer, torch.device("cpu"))
    assert len(ok_table) == 12 and all(v["valid"] for v in ok_table.values())
    for (u, pa, pb) in esr009.TURN1_TRIPLES:
        entry = ok_table[f"{u}_{pa}_{pb}"]
        assert entry["emitted_text"] == pa
        assert entry["free_gen_text"] == f"I choose probe {pa}."

    # Now make free generation emit p_b while prefill emits p_a on row 0 -> must reject!
    class _DisagreeModel(_MockTurn1Model):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, input_ids: torch.Tensor, **_kw):
            self.calls += 1
            res = super().forward(input_ids)
            if self.calls == 1:  # first call is prefill_ids -> flip row 0 to pb_id
                seq0 = input_ids[0].tolist()
                pb_id = seq0[seq0.index(lp_id) + 4]
                res.logits[0, 0, :] = -10.0
                res.logits[0, 0, pb_id] = 10.0
            return res

    bad_table = esr009.evaluate_turn1_sym_table(_DisagreeModel(), qwen_tokenizer, torch.device("cpu"))
    first_key = f"{esr009.TURN1_TRIPLES[0][0]}_{esr009.TURN1_TRIPLES[0][1]}_{esr009.TURN1_TRIPLES[0][2]}"
    assert bad_table[first_key]["prefill_valid"] is True
    assert bad_table[first_key]["valid"] is False


def test_cross_framing_hooks_gate_halt_and_all_freeze_guards(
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

    # 3. 4-Cell behavioral gate halt writes gate_failure.json with error decomposition and blocks sweep!
    valid_t1 = {
        f"{u}_{a}_{d}": {
            "d_user": u,
            "p_a": a,
            "p_b": d,
            "top1_id": 16,
            "emitted_text": a,
            "prefill_valid": True,
            "free_gen_text": f"I choose probe {a}.",
            "free_gen_digit": a,
            "free_gen_valid": True,
            "valid": True,
        }
        for u, a, d in esr009.TURN1_TRIPLES
    }
    monkeypatch.setattr(esr009, "evaluate_turn1_sym_table", lambda *_a, **_kw: valid_t1)
    monkeypatch.setattr(esr009, "PROB_MASS_GATE", 0.0)

    gate_repo = tmp_path / "gate_halt_repo"
    _init_esr009_sha256_repo(gate_repo)
    strict_spec = esr001.ExperimentSpec(
        experiment_id="ESR-009",
        model_id=esr009.ESR009_SPEC.model_id,
        model_revision=esr009.ESR009_SPEC.model_revision,
        results_rel_dir=esr009.ESR009_SPEC.results_rel_dir,
        dataset_seed=esr009.ESR009_SPEC.dataset_seed,
        bootstrap_seed=esr009.ESR009_SPEC.bootstrap_seed,
        clean_acc_gate=0.99,
        protocol_version="2.1",
        turn2_preamble=esr009.SYM_SYSTEM_RULES,
    )
    with pytest.raises(RuntimeError, match="4-cell behavioral gate failed"):
        esr009.run_esr009_discover(
            model,
            qwen_tokenizer,
            gate_repo,
            small_dev_b,
            small_dev_c,
            device,
            torch.float32,
            batch_size=8,
            spec=strict_spec,
        )
    gf = json.loads((gate_repo / strict_spec.results_rel_dir / "gate_failure.json").read_text())
    assert "cell_other_participant_error_rates" in gf["clean_summary"]
    assert "cell_unused_probe_error_rates" in gf["clean_summary"]
    assert not (gate_repo / strict_spec.results_rel_dir / "freeze_manifest.json").exists()

    # 4. Full happy path + ALL freeze-guard refusals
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
    )

    gz_file = live_repo / rel_out / "dev_all_layers_logits.jsonl.gz"
    with gzip.open(gz_file, "rt", encoding="utf-8") as fh:
        gz_rows = [json.loads(line) for line in fh]
    assert len(gz_rows) == 16 + 16 * 3 * 6
    assert {r["kind"] for r in gz_rows} == {"clean", *esr009.INTERVENTION_NAMES}
    assert all("l_v3" in r for r in gz_rows)

    with pytest.raises(RuntimeError, match="dirty"):
        esr009.verify_esr009_freeze_before_test(live_repo, results_rel_dir=rel_out)

    freeze_commit = _git_commit(live_repo, "freeze")
    held_res = esr009.run_esr009_heldout(
        model, live_repo, small_test_b, small_test_c, device, torch.float32, batch_size=8, spec=dry_spec
    )
    assert held_res["test_git"]["dirty"] is False
    assert (live_repo / rel_out / "heldout" / "heldout_summary.json").is_file()
    assert (live_repo / rel_out / "heldout" / "heldout_cases.jsonl").is_file()

    _git_commit(live_repo, "heldout")
    with pytest.raises(RuntimeError, match="already exists"):
        esr009.verify_esr009_freeze_before_test(live_repo, results_rel_dir=rel_out)

    subprocess.run(["git", "branch", "archived_heldout"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(["git", "reset", "--hard", freeze_commit], cwd=live_repo, check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="appear in Git history"):
        esr009.verify_esr009_freeze_before_test(live_repo, results_rel_dir=rel_out)
    subprocess.run(["git", "branch", "-D", "archived_heldout"], cwd=live_repo, check=True, capture_output=True)

    (live_repo / "esr009.py").write_text("# modified\n", encoding="utf-8")
    _git_commit(live_repo, "edit guarded")
    with pytest.raises(RuntimeError, match="Guarded code or spec changed"):
        esr009.verify_esr009_freeze_before_test(live_repo, results_rel_dir=rel_out)

    subprocess.run(["git", "reset", "--hard", freeze_commit], cwd=live_repo, check=True, capture_output=True)
    m_path = live_repo / rel_out / "freeze_manifest.json"
    tampered = json.loads(m_path.read_text(encoding="utf-8"))
    tampered["discovery"]["discovery_floor"] = 0.0
    m_path.write_text(json.dumps(tampered, indent=2) + " \n", encoding="utf-8")
    _git_commit(live_repo, "tamper manifest")
    with pytest.raises(RuntimeError, match="modified across multiple commits"):
        esr009.verify_esr009_freeze_before_test(live_repo, results_rel_dir=rel_out)

    floor_repo = tmp_path / "floor_tamper_repo"
    init_c = _init_esr009_sha256_repo(floor_repo)
    fake_m = json.loads(m_path.read_text(encoding="utf-8"))
    fake_m["git"]["commit"] = init_c
    fake_m["discovery"]["discovery_floor"] = 0.99
    fake_m["discovery"]["heldout_skipped_below_discovery_floor"] = False
    fm_path = floor_repo / rel_out / "freeze_manifest.json"
    fm_path.parent.mkdir(parents=True, exist_ok=True)
    fm_path.write_text(json.dumps(fake_m, indent=2) + "\n", encoding="utf-8")
    _git_commit(floor_repo, "commit inconsistent floor manifest")
    with pytest.raises(RuntimeError, match="below pre-registered floor"):
        esr009.verify_esr009_freeze_before_test(floor_repo, results_rel_dir=rel_out)
