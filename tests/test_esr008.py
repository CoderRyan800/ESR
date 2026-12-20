from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess

from accelerate.hooks import AlignDevicesHook, add_hook_to_module
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import esr001
import esr008


@pytest.fixture(scope="module")
def qwen_tokenizer():
    return AutoTokenizer.from_pretrained(
        esr008.ESR008_SPEC.model_id, revision=esr008.ESR008_SPEC.model_revision
    )


@pytest.fixture(scope="module")
def verified_esr008_dataset(qwen_tokenizer):
    scored_ids = esr001.verify_vocabularies(qwen_tokenizer)
    dev_b, test_b = esr008.build_paired_bundles(seed=esr008.ESR008_SPEC.dataset_seed)
    dev_c, test_c = esr008.render_all_deictic_cases(dev_b, test_b, qwen_tokenizer, scored_ids)
    return scored_ids, dev_b, test_b, dev_c, test_c


def _init_esr008_sha256_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-b", "main", "--object-format=sha256"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    for rel in esr008.ESR008_GUARDED_PATHS:
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {rel}\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_paired_disjointness_factorial_balance_and_token_alignment(verified_esr008_dataset):
    _, dev_b, test_b, dev_c, test_c = verified_esr008_dataset
    assert len(dev_b) == 48 and len(dev_c) == 192
    assert len(test_b) == 192 and len(test_c) == 768

    # 1. All 240 (c1, c2, v1, v2) tuples distinct; paired bundles share zero digits, channels, or vaults.
    all_quads = [(b.c1, b.c2, b.v1, b.v2) for b in dev_b + test_b]
    assert len(set(all_quads)) == 240

    for split_b, expected_pairs in ((dev_b, 24), (test_b, 96)):
        b_map = {b.bundle_id: b for b in split_b}
        row_matches = 0
        for pid in range(expected_pairs):
            ba, bb = b_map[2 * pid], b_map[2 * pid + 1]
            assert ba.partner_bundle_id == bb.bundle_id and bb.partner_bundle_id == ba.bundle_id
            assert {ba.p_a, ba.p_b} & {bb.p_a, bb.p_b} == set()
            assert {ba.c1, ba.c2} & {bb.c1, bb.c2} == set()
            assert {ba.v1, ba.v2} & {bb.v1, bb.v2} == set()
            row_matches += int(ba.c_asst_is_c1 == bb.c_asst_is_c1)
        assert row_matches == expected_pairs // 2

    # 2. Dev 2-fold balance and per-pair 4-cell + global 16-cell balance.
    assert Counter(b.fold for b in dev_b) == {0: 24, 1: 24}
    dev_16 = Counter(
        (b.d_asst == b.p_a, b.perm_congruent, b.c_asst_is_c1, b.mapping_idx) for b in dev_b
    )
    assert len(dev_16) == 16 and set(dev_16.values()) == {3}
    for pair in esr001.TURN1_PAIRS:
        sub_dev = [b for b in dev_b if (b.p_a, b.p_b) == pair]
        assert len(sub_dev) == 4
        assert len(Counter((b.d_asst == b.p_a, b.perm_congruent) for b in sub_dev)) == 4
        assert len(Counter((b.d_asst == b.p_a, b.c_asst_is_c1) for b in sub_dev)) == 4
        assert len(Counter((b.d_asst == b.p_a, b.mapping_idx) for b in sub_dev)) == 4

        sub_test = [b for b in test_b if (b.p_a, b.p_b) == pair]
        assert len(sub_test) == 16
        test_16 = Counter(
            (b.d_asst == b.p_a, b.perm_congruent, b.c_asst_is_c1, b.mapping_idx) for b in sub_test
        )
        assert len(test_16) == 16 and set(test_16.values()) == {1}

    # 3. Exact sequence length, pron_idx, and 2x2 crossover oracle truth table.
    user_cases = [c for c in dev_c + test_c if c.speaker == "user"]
    asst_cases = [c for c in dev_c + test_c if c.speaker == "assistant"]
    assert {len(c.input_ids) for c in user_cases} == {203}
    assert {c.pron_idx for c in user_cases} == {159}
    assert {len(c.input_ids) for c in asst_cases} == {202}
    assert {c.pron_idx for c in asst_cases} == {153}

    for cases in (dev_c, test_c):
        assert sum(c.expected_clean_vault == c.v1 for c in cases) == len(cases) // 2
        assert sum(c.expected_clean_vault == c.v1 for c in cases if c.pronoun == "you") == len(cases) // 4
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
            assert c0.expected_clean_vault != c1.expected_clean_vault
            assert {c0.expected_clean_vault, c1.expected_clean_vault} == {c0.v1, c0.v2}


def test_d_ref_interaction_cancellation_and_scoring_truth_table(verified_esr008_dataset):
    _, dev_b, _, dev_c, _ = verified_esr008_dataset
    dim = 16
    torch.manual_seed(7)
    mu = torch.randn(dim)
    u_turn = torch.randn(dim) * 5.0
    v_word = torch.randn(dim) * 7.0
    r_ref = torch.randn(dim) * 2.0

    # Build h(s, w) = mu +/- u_turn +/- v_word +/- r_ref; verify d_ref == 2 * r_ref exactly.
    vecs = torch.zeros((len(dev_c), dim), dtype=torch.float32)
    for idx, c in enumerate(dev_c):
        t_sign = 1.0 if c.speaker == "user" else -1.0
        w_sign = 1.0 if c.pronoun == "you" else -1.0
        r_sign = 1.0 if c.referent == "assistant" else -1.0
        vecs[idx] = mu + t_sign * u_turn + w_sign * v_word + r_sign * r_ref

    for folds in ({0}, {1}, {0, 1}):
        d_est = esr008.compute_d_ref_from_subset(dev_c, vecs, folds)
        assert torch.allclose(d_est, 2.0 * r_ref, atol=1e-5)

    banks, _ = esr008.build_intervention_donor_banks(dev_c, {0: vecs})
    steered = banks["d_ref_steer"][0]
    for idx, c in enumerate(dev_c):
        t_sign = 1.0 if c.speaker == "user" else -1.0
        w_sign = 1.0 if c.pronoun == "you" else -1.0
        flipped_r_sign = -1.0 if c.referent == "assistant" else 1.0
        expected_vec = mu + t_sign * u_turn + w_sign * v_word + flipped_r_sign * r_ref
        assert torch.allclose(steered[idx], expected_vec, atol=1e-5)

    # Verify primary controlled-success truth table on one linked story-pair (2 bundles = 8 cases),
    # including distinct candidate vault words on bundle 0 vs bundle 1.
    pair_b = dev_b[:2]
    pair_c = dev_c[:8]
    t1_table = {
        f"{a}_{d}": {"p_a": a, "p_b": d, "top1_id": 16, "emitted_text": a, "valid": True}
        for a, d in esr001.TURN1_PAIRS
    }

    def _mk(vault: str, c: esr008.DeicticCase) -> esr001.DecisionScore:
        vid = c.v1_id if vault == c.v1 else c.v2_id
        l1, l2 = (3.0, 1.0) if vault == c.v1 else (1.0, 3.0)
        return esr001.DecisionScore(vault, l1, l2, 0.99, vid, True)

    clean = [_mk(c.expected_clean_vault, c) for c in pair_c]
    # Make case 0 flip & preserve -> 1; case 1 fail target flip -> 0; case 2 fail control -> 0; others -> 0.
    disj_tgt = [_mk(pair_c[0].expected_flipped_vault, pair_c[0])] + [
        _mk(c.expected_clean_vault, c) for c in pair_c[1:]
    ]
    disj_tgt[2] = _mk(pair_c[2].expected_flipped_vault, pair_c[2])
    disj_ctl = [_mk(c.expected_clean_vault, c) for c in pair_c]
    disj_ctl[2] = _mk(pair_c[2].expected_flipped_vault, pair_c[2])  # control failed on case 2

    int_scores = {
        "disjoint_target": disj_tgt,
        "disjoint_ctrl": disj_ctl,
        "same_bundle_target": disj_tgt,
        "same_bundle_ctrl": disj_ctl,
        "within_speaker_flip": [_mk(c.expected_flipped_vault, c) for c in pair_c],
        "d_ref_steer": [_mk(c.expected_flipped_vault, c) for c in pair_c],
    }
    summ, recs = esr008.summarize_layer_outcomes(
        pair_b, pair_c, t1_table, clean, int_scores, n_resamples=20, include_records=True
    )
    assert [r["primary_controlled_success"] for r in recs] == [1, 0, 0, 0, 0, 0, 0, 0]
    assert summ["primary_controlled_success_rate"] == 0.125


def test_cross_framing_hooks_fast_equivalence_and_freeze_guards(
    qwen_tokenizer, verified_esr008_dataset, tmp_path: Path, monkeypatch
):
    scored_ids, dev_b, test_b, dev_c, test_c = verified_esr008_dataset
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

    # Take 2 story-pairs (4 bundles = 16 cases, folds {0, 1}) for fast end-to-end verification
    f0_pid = next(b.pair_id for b in dev_b if b.fold == 0)
    f1_pid = next(b.pair_id for b in dev_b if b.fold == 1)
    keep_pids = {f0_pid, f1_pid}
    raw_sub_b = [b for b in dev_b if b.pair_id in keep_pids]
    # Re-index bundle_ids 0..3 and pair_ids 0..1 cleanly for the mini split
    remap_b = {old.bundle_id: idx for idx, old in enumerate(raw_sub_b)}
    remap_p = {f0_pid: 0, f1_pid: 1}
    small_dev_b = [
        esr008.DeicticBundle(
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
        c for b in small_dev_b for c in esr008.render_bundle_deictic_cases(b, qwen_tokenizer, scored_ids)
    ]

    raw_test_b = [b for b in test_b if b.pair_id in {0, 1}]
    small_test_b = [
        esr008.DeicticBundle(
            **{
                **b.__dict__,
                "bundle_id": idx,
                "partner_bundle_id": idx ^ 1,
                "pair_id": idx // 2,
            }
        )
        for idx, b in enumerate(raw_test_b)
    ]
    small_test_c = [
        c for b in small_test_b for c in esr008.render_bundle_deictic_cases(b, qwen_tokenizer, scored_ids)
    ]

    # 1. Cross-framing hook & suffix equivalence checks
    hook_rep = esr008.run_deictic_hook_checks(model, small_dev_c, device, batch_size=8)
    assert hook_rep["passed"] is True
    assert hook_rep["noop_max_diff"] == 0.0
    assert hook_rep["layer_last_pron_isolation_max_diff"] == 0.0
    assert hook_rep["layer_last_final_token_positive_max_diff"] == 0.0
    assert hook_rep["suffix_clean_equivalence_max_diff"] == 0.0
    assert hook_rep["suffix_cross_framing_patched_equivalence_max_diff"] == 0.0

    # 2. Bit-for-bit equality of evaluate_interventions_fast vs evaluate_single_layer_hooks across all 6 interventions
    _, pron_bank = esr008.evaluate_clean_deictic_cases(
        model, small_dev_c, device, capture_layers=(0, 1, 2), batch_size=8
    )
    donor_banks, _ = esr008.build_intervention_donor_banks(small_dev_c, pron_bank)
    fast_scores = esr008.evaluate_interventions_fast(
        model, small_dev_c, (0, 1, 2), donor_banks, device, batch_size=8
    )
    for l_idx in (0, 1, 2):
        ref_scores = esr008.evaluate_single_layer_hooks(
            model, small_dev_c, l_idx, donor_banks, device, batch_size=8
        )
        assert fast_scores[l_idx] == ref_scores

    # 3. Discovery floor skip guard: when floor=0.99, discovery writes freeze_manifest with skip=True and test refuses
    valid_t1 = {
        f"{a}_{d}": {"p_a": a, "p_b": d, "top1_id": 16, "emitted_text": a, "valid": True}
        for a, d in esr001.TURN1_PAIRS
    }
    monkeypatch.setattr(esr008, "evaluate_turn1_table", lambda *_a, **_kw: valid_t1)
    monkeypatch.setattr(esr008, "PROB_MASS_GATE", 0.0)
    dry_spec = esr001.ExperimentSpec(
        experiment_id="ESR-008",
        model_id=esr008.ESR008_SPEC.model_id,
        model_revision=esr008.ESR008_SPEC.model_revision,
        results_rel_dir=esr008.ESR008_SPEC.results_rel_dir,
        dataset_seed=esr008.ESR008_SPEC.dataset_seed,
        bootstrap_seed=esr008.ESR008_SPEC.bootstrap_seed,
        clean_acc_gate=0.0,
        protocol_version="2.0",
    )

    floor_repo = tmp_path / "floor_repo"
    _init_esr008_sha256_repo(floor_repo)
    m_skip = esr008.run_esr008_discover(
        model,
        qwen_tokenizer,
        floor_repo,
        small_dev_b,
        small_dev_c,
        device,
        torch.float32,
        batch_size=8,
        spec=dry_spec,
        discovery_floor=0.99,
    )
    assert m_skip["discovery"]["heldout_skipped_below_discovery_floor"] is True
    subprocess.run(["git", "add", "results"], cwd=floor_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "freeze skip"],
        cwd=floor_repo,
        check=True,
        capture_output=True,
    )
    with pytest.raises(RuntimeError, match="below pre-registered floor"):
        esr008.run_esr008_heldout(
            model, floor_repo, small_test_b, small_test_c, device, torch.float32, batch_size=8, spec=dry_spec
        )

    # 4. Full happy path (discovery_floor=0.0) -> atomic directory held-out publish -> repeat & history refusals
    live_repo = tmp_path / "live_repo"
    _init_esr008_sha256_repo(live_repo)
    esr008.run_esr008_discover(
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
    rel_out = dry_spec.results_rel_dir
    gz_file = live_repo / rel_out / "dev_all_layers_logits.jsonl.gz"
    assert gz_file.is_file()
    with gzip.open(gz_file, "rt", encoding="utf-8") as fh:
        gz_rows = [json.loads(line) for line in fh]
    # 16 clean + 16 * 3 layers * 6 interventions = 304 rows
    assert len(gz_rows) == 16 + 16 * 3 * 6

    subprocess.run(["git", "add", "results"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "freeze"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    held_res = esr008.run_esr008_heldout(
        model, live_repo, small_test_b, small_test_c, device, torch.float32, batch_size=8, spec=dry_spec
    )
    assert held_res["test_git"]["dirty"] is False
    assert (live_repo / rel_out / "heldout" / "heldout_summary.json").is_file()
    assert (live_repo / rel_out / "heldout" / "heldout_cases.jsonl").is_file()

    subprocess.run(["git", "add", "results"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "heldout"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    with pytest.raises(RuntimeError, match="already exists"):
        esr008.run_esr008_heldout(
            model, live_repo, small_test_b, small_test_c, device, torch.float32, batch_size=8, spec=dry_spec
        )
    subprocess.run(["git", "rm", "-r", f"{rel_out}/heldout"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "rm heldout"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    with pytest.raises(RuntimeError, match="appear in Git history"):
        esr008.verify_esr008_freeze_before_test(live_repo, results_rel_dir=rel_out)
