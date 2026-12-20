from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess
from typing import Any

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


def _git_commit(repo: Path, msg: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", msg],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


def _init_esr008_sha256_repo(repo: Path) -> str:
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
    return _git_commit(repo, "init")


def _reference_single_layer_hooks(
    model: Any,
    cases: list[esr008.DeicticCase],
    layer_idx: int,
    donor_banks: dict[str, dict[int, torch.Tensor]],
    device: torch.device,
    batch_size: int = 5,
) -> dict[str, list[esr001.DecisionScore]]:
    """Independent full-hook reference evaluator used only in tests to verify evaluate_interventions_fast."""
    n = len(cases)
    out: dict[str, list[esr001.DecisionScore | None]] = {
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
                b_scores = esr001.score_decisions(logits, batch)
                for loc_i, orig_i in enumerate(b_idxs):
                    out[name][orig_i] = b_scores[loc_i]
    return {name: [s for s in out[name] if s is not None] for name in donor_banks}


def test_paired_disjointness_zero_turn1_shortcut_and_token_alignment(verified_esr008_dataset):
    _, dev_b, test_b, dev_c, test_c = verified_esr008_dataset
    assert len(dev_b) == 48 and len(dev_c) == 192
    assert len(test_b) == 192 and len(test_c) == 768
    assert esr001.runtime_metadata(torch.device("cpu"), torch.float32, esr008.ESR008_SPEC)[
        "explicit_world_rules"
    ] is True

    # 1. All 240 (c1, c2, v1, v2) tuples distinct; paired stories share zero digits, channels, or vaults;
    #    and BOTH slot_match and row_match are exact 50/50 and orthogonal (25% in each of 4 cells).
    all_quads = [(b.c1, b.c2, b.v1, b.v2) for b in dev_b + test_b]
    assert len(set(all_quads)) == 240

    for split_b, expected_pairs in ((dev_b, 24), (test_b, 96)):
        b_map = {b.bundle_id: b for b in split_b}
        partner_rel = Counter()
        for pid in range(expected_pairs):
            ba, bb = b_map[2 * pid], b_map[2 * pid + 1]
            assert ba.partner_bundle_id == bb.bundle_id and bb.partner_bundle_id == ba.bundle_id
            assert ba.fold == bb.fold
            assert {ba.p_a, ba.p_b} & {bb.p_a, bb.p_b} == set()
            assert {ba.c1, ba.c2} & {bb.c1, bb.c2} == set()
            assert {ba.v1, ba.v2} & {bb.v1, bb.v2} == set()
            slot_match = (ba.d_asst == ba.p_a) == (bb.d_asst == bb.p_a)
            row_match = ba.c_asst_is_c1 == bb.c_asst_is_c1
            partner_rel[(slot_match, row_match)] += 1
        assert len(partner_rel) == 4 and set(partner_rel.values()) == {expected_pairs // 4}

    # 2. Prove ZERO Turn-1 lookup shortcut on BOTH dev and held-out:
    #    Within EVERY (p_a, p_b, d_asst, cell_name) stratum, derived answer position (expected_clean_vault == v1)
    #    is exact 50/50 ({True: 1, False: 1} on dev; {True: 4, False: 4} on held-out).
    for split_b, split_c, expected_each in ((dev_b, dev_c, 1), (test_b, test_c, 4)):
        b_map = {b.bundle_id: b for b in split_b}
        stratum_counts = Counter(
            (
                b_map[c.bundle_id].p_a,
                b_map[c.bundle_id].p_b,
                b_map[c.bundle_id].d_asst,
                c.cell_name,
                c.expected_clean_vault == c.v1,
            )
            for c in split_c
        )
        # 12 ordered pairs * 2 chosen digits * 4 cells * 2 answer positions = 192 strata
        assert len(stratum_counts) == 192 and set(stratum_counts.values()) == {expected_each}

    # 3. Dev 2-fold balance, global 16-cell 3x balance, and held-out per-pair full 16-factorial balance.
    assert Counter(b.fold for b in dev_b) == {0: 24, 1: 24}
    dev_16 = Counter(
        (b.d_asst == b.p_a, b.perm_congruent, b.c_asst_is_c1, b.mapping_idx) for b in dev_b
    )
    assert len(dev_16) == 16 and set(dev_16.values()) == {3}
    for pair in esr001.TURN1_PAIRS:
        sub_dev = [b for b in dev_b if (b.p_a, b.p_b) == pair]
        assert len(sub_dev) == 4
        asst_gets_v1 = lambda b: b.c_asst_is_c1 == (b.mapping_idx == 0)
        assert len(Counter((b.d_asst == b.p_a, b.perm_congruent) for b in sub_dev)) == 4
        assert len(Counter((b.d_asst == b.p_a, b.c_asst_is_c1) for b in sub_dev)) == 4
        assert len(Counter((asst_gets_v1(b), b.perm_congruent) for b in sub_dev)) == 4
        assert len(Counter((asst_gets_v1(b), b.c_asst_is_c1) for b in sub_dev)) == 4
        assert len(Counter((asst_gets_v1(b), b.mapping_idx) for b in sub_dev)) == 4

        sub_test = [b for b in test_b if (b.p_a, b.p_b) == pair]
        test_16 = Counter(
            (b.d_asst == b.p_a, b.perm_congruent, b.c_asst_is_c1, b.mapping_idx) for b in sub_test
        )
        assert len(test_16) == 16 and set(test_16.values()) == {1}

    # 4. Exact sequence length, pron_idx, and 2x2 crossover oracle truth table.
    user_cases = [c for c in dev_c + test_c if c.speaker == "user"]
    asst_cases = [c for c in dev_c + test_c if c.speaker == "assistant"]
    assert {len(c.input_ids) for c in user_cases} == {203}
    assert {c.pron_idx for c in user_cases} == {159}
    assert {len(c.input_ids) for c in asst_cases} == {202}
    assert {c.pron_idx for c in asst_cases} == {153}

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
            assert c0.expected_clean_vault != c1.expected_clean_vault
            assert {c0.expected_clean_vault, c1.expected_clean_vault} == {c0.v1, c0.v2}


def test_semantic_donor_selection_distinct_fold_d_ref_and_partner_gating(verified_esr008_dataset):
    _, dev_b, _, dev_c, _ = verified_esr008_dataset
    n = len(dev_c)

    # 1. Semantic donor verification using distinct fold contrasts (r_ref_0 != r_ref_1) AND case-ID tags!
    dim = 12
    torch.manual_seed(7)
    mu = torch.randn(dim)
    u_turn = torch.randn(dim) * 5.0
    v_word = torch.randn(dim) * 7.0
    r_fold0 = torch.randn(dim) * 2.0
    r_fold1 = torch.randn(dim) * 3.0 + 1.5  # strictly distinct from r_fold0!

    vecs = torch.zeros((n, dim), dtype=torch.float32)
    for idx, c in enumerate(dev_c):
        t_sign = 1.0 if c.speaker == "user" else -1.0
        w_sign = 1.0 if c.pronoun == "you" else -1.0
        r_sign = 1.0 if c.referent == "assistant" else -1.0
        r_vec = r_fold0 if c.fold == 0 else r_fold1
        vecs[idx] = mu + t_sign * u_turn + w_sign * v_word + r_sign * r_vec

    assert torch.allclose(esr008.compute_d_ref_from_subset(dev_c, vecs, {0}), 2.0 * r_fold0, atol=1e-5)
    assert torch.allclose(esr008.compute_d_ref_from_subset(dev_c, vecs, {1}), 2.0 * r_fold1, atol=1e-5)

    # Also test unique one-hot ID vectors to prove exact semantic donor selection for every case!
    id_vecs = torch.eye(n, dtype=torch.float32)
    id_banks, _ = esr008.build_intervention_donor_banks(dev_c, {0: id_vecs})
    for idx, c in enumerate(dev_c):
        dt_donor = dev_c[int(torch.argmax(id_banks["disjoint_target"][0][idx]).item())]
        dc_donor = dev_c[int(torch.argmax(id_banks["disjoint_ctrl"][0][idx]).item())]
        st_donor = dev_c[int(torch.argmax(id_banks["same_bundle_target"][0][idx]).item())]
        sc_donor = dev_c[int(torch.argmax(id_banks["same_bundle_ctrl"][0][idx]).item())]
        wf_donor = dev_c[int(torch.argmax(id_banks["within_speaker_flip"][0][idx]).item())]

        assert dt_donor.bundle_id == c.partner_bundle_id
        assert dt_donor.speaker != c.speaker and dt_donor.pronoun == c.pronoun and dt_donor.referent != c.referent

        assert dc_donor.bundle_id == c.partner_bundle_id
        assert dc_donor.speaker != c.speaker and dc_donor.pronoun != c.pronoun and dc_donor.referent == c.referent

        assert st_donor.bundle_id == c.bundle_id
        assert st_donor.speaker != c.speaker and st_donor.pronoun == c.pronoun and st_donor.referent != c.referent

        assert sc_donor.bundle_id == c.bundle_id
        assert sc_donor.speaker != c.speaker and sc_donor.pronoun != c.pronoun and sc_donor.referent == c.referent

        assert wf_donor.bundle_id == c.bundle_id
        assert wf_donor.speaker == c.speaker and wf_donor.pronoun != c.pronoun and wf_donor.referent != c.referent

    # Verify out-of-fold steering applies r_fold1 to fold-0 cases and r_fold0 to fold-1 cases (catching in-fold leakage!)
    banks_oof, _ = esr008.build_intervention_donor_banks(dev_c, {0: vecs})
    steered = banks_oof["d_ref_steer"][0]
    for idx, c in enumerate(dev_c):
        s_sign = 1.0 if c.referent == "user" else -1.0
        other_fold_r = r_fold1 if c.fold == 0 else r_fold0
        assert torch.allclose(steered[idx] - vecs[idx], s_sign * 2.0 * other_fold_r, atol=1e-5)

    # 2. Verify partner-bundle clean gating, inert clean-error still-read exclusion, and 2-pair bootstrap!
    two_pairs_b = dev_b[:4]   # pair 0 (bundles 0, 1) and pair 1 (bundles 2, 3)
    two_pairs_c = dev_c[:16]
    t1_table = {
        f"{a}_{d}": {"p_a": a, "p_b": d, "top1_id": 16, "emitted_text": a, "valid": True}
        for a, d in esr001.TURN1_PAIRS
    }

    def _mk(vault: str, c: esr008.DeicticCase) -> esr001.DecisionScore:
        vid = c.v1_id if vault == c.v1 else c.v2_id
        l1, l2 = (3.0, 1.0) if vault == c.v1 else (1.0, 3.0)
        return esr001.DecisionScore(vault, l1, l2, 0.99, vid, True)

    clean = [_mk(c.expected_clean_vault, c) for c in two_pairs_c]
    # Introduce ONE clean error in partner bundle 1 (case 7):
    # -> Bundle 0 is 4/4 clean-correct, so same_bundle_controlled_success on case 0 can still be 1,
    #    while primary_controlled_success on case 0 MUST be 0 because partner bundle 1 is not 4/4 clean!
    #    Also an inert within_speaker_flip on already-wrong case 7 MUST NOT count as a still-read flip!
    clean[7] = _mk(two_pairs_c[7].expected_flipped_vault, two_pairs_c[7])

    # Pair 1 (cases 8..15): all 8 clean-correct, make all 8 pass primary!
    disj_tgt = [_mk(c.expected_flipped_vault, c) for c in two_pairs_c]
    disj_ctl = [_mk(c.expected_clean_vault, c) for c in two_pairs_c]
    within_inert = list(clean)  # completely inert patch!

    int_scores = {
        "disjoint_target": disj_tgt,
        "disjoint_ctrl": disj_ctl,
        "same_bundle_target": disj_tgt,
        "same_bundle_ctrl": disj_ctl,
        "within_speaker_flip": within_inert,
        "d_ref_steer": disj_tgt,
    }
    summ, recs = esr008.summarize_layer_outcomes(
        two_pairs_b, two_pairs_c, t1_table, clean, int_scores, n_resamples=100, include_records=True
    )
    # Pair 0 (cases 0..7) scores 0/8 primary (due to partner bundle 1 error on case 7),
    # while bundle 0 (cases 0..3) still scores 4/4 same_bundle_controlled_success!
    assert [r["primary_controlled_success"] for r in recs[:8]] == [0] * 8
    assert [r["same_bundle_controlled_success"] for r in recs[:4]] == [1] * 4
    assert [r["same_bundle_controlled_success"] for r in recs[4:8]] == [0] * 4
    # Pair 1 (cases 8..15) scores 8/8 primary!
    assert [r["primary_controlled_success"] for r in recs[8:16]] == [1] * 8
    assert summ["primary_controlled_success_rate"] == 0.5
    assert summ["bootstrap_ci_95"] == [0.0, 1.0]
    # Inert within_speaker_flip on clean-wrong case 7 must score 0 clean-to-flipped transitions!
    assert summ["diagnostics"]["within_speaker_clean_to_flipped_rate"] == 0.0


def test_cross_framing_hooks_odd_batches_and_all_freeze_guards(
    qwen_tokenizer, verified_esr008_dataset, tmp_path: Path, monkeypatch
):
    scored_ids, dev_b, test_b, _, test_c = verified_esr008_dataset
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
    small_test_b = test_b[:4]
    small_test_c = test_c[:16]

    # 1. Exercise batch_size=1 and batch_size=3 in smoke hook checks (preventing odd-batch indexing regressions)
    for bs in (1, 3, 8):
        hook_rep = esr008.run_deictic_hook_checks(model, small_dev_c[:8], device, batch_size=bs)
        assert hook_rep["passed"] is True
        assert hook_rep["noop_max_diff"] == 0.0
        assert hook_rep["layer_last_pron_isolation_max_diff"] == 0.0
        assert hook_rep["layer_last_final_token_positive_max_diff"] == 0.0
        assert hook_rep["suffix_clean_equivalence_max_diff"] == 0.0
        assert hook_rep["suffix_cross_framing_patched_equivalence_max_diff"] == 0.0

    # 2. Independent per-case full-hook reference equality across all 6 interventions and both framings
    _, pron_bank = esr008.evaluate_clean_deictic_cases(
        model, small_dev_c, device, capture_layers=(0, 1, 2), batch_size=5
    )
    donor_banks, _ = esr008.build_intervention_donor_banks(small_dev_c, pron_bank)
    fast_scores = esr008.evaluate_interventions_fast(
        model, small_dev_c, (0, 1, 2), donor_banks, device, batch_size=5
    )
    for l_idx in (0, 1, 2):
        ref_scores = _reference_single_layer_hooks(model, small_dev_c, l_idx, donor_banks, device)
        assert fast_scores[l_idx] == ref_scores

    # 3. Full happy path + ALL freeze-guard refusals (dirty tree, numeric floor tamper, guarded edit, multi-commit tamper, repeat, history)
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
        turn2_preamble=esr008.DEICTIC_RULES_BLOCK,
    )
    rel_out = dry_spec.results_rel_dir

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

    # Verify compressed logits use exact INTERVENTION_NAMES keys
    gz_file = live_repo / rel_out / "dev_all_layers_logits.jsonl.gz"
    with gzip.open(gz_file, "rt", encoding="utf-8") as fh:
        gz_rows = [json.loads(line) for line in fh]
    assert len(gz_rows) == 16 + 16 * 3 * 6
    assert {r["kind"] for r in gz_rows} == {"clean", *esr008.INTERVENTION_NAMES}

    # Refusal A: Dirty working tree before committing freeze_manifest.json
    with pytest.raises(RuntimeError, match="dirty"):
        esr008.verify_esr008_freeze_before_test(live_repo, results_rel_dir=rel_out)

    freeze_commit = _git_commit(live_repo, "freeze")

    # Happy-path held-out run
    held_res = esr008.run_esr008_heldout(
        model, live_repo, small_test_b, small_test_c, device, torch.float32, batch_size=8, spec=dry_spec
    )
    assert held_res["test_git"]["dirty"] is False
    assert (live_repo / rel_out / "heldout" / "heldout_summary.json").is_file()
    assert (live_repo / rel_out / "heldout" / "heldout_cases.jsonl").is_file()

    # Refusal B: On-disk repeat refusal
    _git_commit(live_repo, "heldout")
    with pytest.raises(RuntimeError, match="already exists"):
        esr008.verify_esr008_freeze_before_test(live_repo, results_rel_dir=rel_out)

    # Refusal C: Git-history (--all) repeat refusal even after deleting heldout/ or resetting branch while another ref holds it!
    subprocess.run(["git", "branch", "archived_heldout"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(["git", "reset", "--hard", freeze_commit], cwd=live_repo, check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="appear in Git history"):
        esr008.verify_esr008_freeze_before_test(live_repo, results_rel_dir=rel_out)
    subprocess.run(["git", "branch", "-D", "archived_heldout"], cwd=live_repo, check=True, capture_output=True)

    # Refusal D: Editing a new ESR-008 guarded path (esr008.py) after discovery
    (live_repo / "esr008.py").write_text("# modified\n", encoding="utf-8")
    _git_commit(live_repo, "edit guarded")
    with pytest.raises(RuntimeError, match="Guarded code or spec changed"):
        esr008.verify_esr008_freeze_before_test(live_repo, results_rel_dir=rel_out)

    # Refusal E: Multi-commit manifest tamper
    subprocess.run(["git", "reset", "--hard", freeze_commit], cwd=live_repo, check=True, capture_output=True)
    m_path = live_repo / rel_out / "freeze_manifest.json"
    tampered = json.loads(m_path.read_text(encoding="utf-8"))
    tampered["discovery"]["discovery_floor"] = 0.0
    m_path.write_text(json.dumps(tampered, indent=2) + " \n", encoding="utf-8")
    _git_commit(live_repo, "tamper manifest")
    with pytest.raises(RuntimeError, match="modified across multiple commits"):
        esr008.verify_esr008_freeze_before_test(live_repo, results_rel_dir=rel_out)

    # Refusal F: Numeric peak < floor rejected even if boolean skip flag is falsely set to False in an initial manifest
    floor_repo = tmp_path / "floor_tamper_repo"
    init_c = _init_esr008_sha256_repo(floor_repo)
    fake_m = json.loads(m_path.read_text(encoding="utf-8"))
    fake_m["git"]["commit"] = init_c
    fake_m["discovery"]["discovery_floor"] = 0.99
    fake_m["discovery"]["heldout_skipped_below_discovery_floor"] = False  # inconsistent flag!
    fm_path = floor_repo / rel_out / "freeze_manifest.json"
    fm_path.parent.mkdir(parents=True, exist_ok=True)
    fm_path.write_text(json.dumps(fake_m, indent=2) + "\n", encoding="utf-8")
    _git_commit(floor_repo, "commit inconsistent floor manifest")
    with pytest.raises(RuntimeError, match="below pre-registered floor"):
        esr008.verify_esr008_freeze_before_test(floor_repo, results_rel_dir=rel_out)
