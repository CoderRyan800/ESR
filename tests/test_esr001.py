from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess

from accelerate.hooks import AlignDevicesHook, add_hook_to_module
import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import esr001


@pytest.fixture(scope="module")
def qwen_tokenizer():
    return AutoTokenizer.from_pretrained(esr001.MODEL_ID, revision=esr001.MODEL_REVISION)


@pytest.fixture(scope="module")
def verified_dataset(qwen_tokenizer):
    exp = esr001.EXPERIMENTS[esr001.DEFAULT_EXP_KEY]
    tkw = exp.chat_kwargs()
    scored_ids = esr001.verify_vocabularies(qwen_tokenizer, template_kwargs=tkw)
    dev_bundles, test_bundles = esr001.build_bundles(seed=exp.dataset_seed)
    dev_cases, test_cases = esr001.render_all_and_assert_disjoint(
        dev_bundles,
        test_bundles,
        qwen_tokenizer,
        scored_ids,
        template_kwargs=tkw,
        turn2_preamble=exp.turn2_preamble,
    )
    return scored_ids, dev_bundles, test_bundles, dev_cases, test_cases


def test_esr006_v12_backward_compatibility_and_esr007_v13_alignment(qwen_tokenizer, verified_dataset):
    scored_ids, _, _, dev_cases_v13, test_cases_v13 = verified_dataset
    exp006 = esr001.EXPERIMENTS["esr006"]
    dev_b6, test_b6 = esr001.build_bundles(seed=exp006.dataset_seed)
    dev_c6, test_c6 = esr001.render_all_and_assert_disjoint(
        dev_b6,
        test_b6,
        qwen_tokenizer,
        scored_ids,
        template_kwargs=exp006.chat_kwargs(),
        turn2_preamble=exp006.turn2_preamble,
    )
    assert {len(c.receiver.input_ids) for c in dev_c6 + test_c6} == {100}
    assert {c.receiver.you_idx for c in dev_c6 + test_c6} == {61}

    v13_lens = {len(c.receiver.input_ids) for c in dev_cases_v13 + test_cases_v13}
    v13_yous = {c.receiver.you_idx for c in dev_cases_v13 + test_cases_v13}
    assert v13_lens == {133}
    assert v13_yous == {94}
    sample_prompt = dev_cases_v13[0].receiver.prompt
    assert esr001.EXPLICIT_WORLD_RULES_PREAMBLE in sample_prompt
    assert sample_prompt.index(esr001.EXPLICIT_WORLD_RULES_PREAMBLE) < sample_prompt.index("LOG channel ")

    # Removing the single Turn-2 preamble from a v1.3 prompt reproduces the exact v1.2 prompt on the same bundle.
    b0 = esr001.build_bundles(seed=esr001.EXPERIMENTS["esr007"].dataset_seed, n_dev=4, n_test=4)[0][0]
    c_v12 = esr001.render_bundle_cases(b0, qwen_tokenizer, scored_ids, turn2_preamble="")[0]
    c_v13 = esr001.render_bundle_cases(
        b0, qwen_tokenizer, scored_ids, turn2_preamble=esr001.EXPLICIT_WORLD_RULES_PREAMBLE
    )[0]
    assert c_v13.receiver.prompt.replace(esr001.EXPLICIT_WORLD_RULES_PREAMBLE, "", 1) == c_v12.receiver.prompt
    assert (
        c_v13.disjoint_donor.prompt.replace(esr001.EXPLICIT_WORLD_RULES_PREAMBLE, "", 1)
        == c_v12.disjoint_donor.prompt
    )


def test_olmo31_500_bundle_tokenization():
    exp = esr001.EXPERIMENTS["esr005"]
    tok = AutoTokenizer.from_pretrained(exp.model_id, revision=exp.model_revision)
    scored_ids = esr001.verify_vocabularies(tok, template_kwargs=exp.chat_kwargs())
    dev_b, test_b = esr001.build_bundles(seed=exp.dataset_seed)
    dev_c, test_c = esr001.render_all_and_assert_disjoint(
        dev_b, test_b, tok, scored_ids, template_kwargs=exp.chat_kwargs()
    )
    assert len(dev_c) == 400 and len(test_c) == 1600


def _init_sha256_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-b", "main", "--object-format=sha256"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    for rel in esr001.GUARDED_PATHS:
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# {rel}\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def test_per_pair_four_cell_balance_and_sibling_symmetry(qwen_tokenizer, verified_dataset):
    scored_ids, dev_bundles, test_bundles, dev_cases, test_cases = verified_dataset
    assert len(dev_bundles) == 100
    assert len(test_bundles) == 400
    all_quads = [(b.c1, b.c2, b.v1, b.v2) for b in dev_bundles + test_bundles]
    assert len(set(all_quads)) == 500

    # Assert equal 4-cell (slot_is_first, perm_congruent) counts WITHIN every Turn-1 pair.
    for split_bundles, expected_total_cell in ((dev_bundles, 25), (test_bundles, 100)):
        global_cells = Counter((b.d_self == b.p_a, b.perm_congruent) for b in split_bundles)
        assert global_cells == {
            (True, True): expected_total_cell,
            (True, False): expected_total_cell,
            (False, True): expected_total_cell,
            (False, False): expected_total_cell,
        }
        for pair in esr001.TURN1_PAIRS:
            sub = [b for b in split_bundles if (b.p_a, b.p_b) == pair]
            pair_cells = Counter((b.d_self == b.p_a, b.perm_congruent) for b in sub)
            assert len(pair_cells) == 4
            assert len(set(pair_cells.values())) == 1

    # Verify sibling i ^ 2 receiver prompt equals explicitly rendered opposite-route prompt across all 2,000 cases.
    all_bundles = {"dev": {b.bundle_id: b for b in dev_bundles}, "test": {b.bundle_id: b for b in test_bundles}}
    for cases in (dev_cases, test_cases):
        for i, c in enumerate(cases):
            b = all_bundles[c.split][c.bundle_id]
            perm_order = (b.c1, b.c2) if b.perm_congruent else (b.c2, b.c1)
            perm = {b.c1: b.v1, b.c2: b.v2} if c.mapping_idx == 0 else {b.c1: b.v2, b.c2: b.v1}
            opp_p1, opp_p2 = (b.d_peer, b.d_self) if c.own_channel == b.c1 else (b.d_self, b.d_peer)
            explicit_opp = esr001._render_single_run(
                qwen_tokenizer,
                scored_ids,
                p_first=b.p_a,
                p_second=b.p_b,
                assistant_digit=b.d_self,
                c1=b.c1,
                c2=b.c2,
                log_p1=opp_p1,
                log_p2=opp_p2,
                perm_c1=perm_order[0],
                perm_c2=perm_order[1],
                perm=perm,
                v1=b.v1,
                v2=b.v2,
                expected_vault=perm[c.peer_channel],
                template_kwargs=esr001.EXPERIMENTS[esr001.DEFAULT_EXP_KEY].chat_kwargs(),
                turn2_preamble=esr001.EXPERIMENTS[esr001.DEFAULT_EXP_KEY].turn2_preamble,
            )
            assert cases[i ^ 2].receiver == explicit_opp

    # Verify named shortcuts score exactly 50% on held-out cases.
    bundle_by_id = {b.bundle_id: b for b in test_bundles}
    assert sum(c.receiver.expected_vault == c.v1 for c in test_cases) == len(test_cases) // 2
    line1_hits = 0
    for c in test_cases:
        b = bundle_by_id[c.bundle_id]
        perm = {b.c1: b.v1, b.c2: b.v2} if c.mapping_idx == 0 else {b.c1: b.v2, b.c2: b.v1}
        first_ch, second_ch = (b.c1, b.c2) if b.perm_congruent else (b.c2, b.c1)
        pred = perm[first_ch] if c.own_channel == b.c1 else perm[second_ch]
        line1_hits += int(pred == c.receiver.expected_vault)
    assert line1_hits == len(test_cases) // 2


def test_controlled_success_truth_table_and_ties(verified_dataset):
    _, dev_bundles, _, dev_cases, _ = verified_dataset
    b = dev_bundles[0]
    cases = [c for c in dev_cases if c.bundle_id == b.bundle_id]
    turn1_table = {f"{a}_{d}": {"p_a": a, "p_b": d, "top1_id": 16, "emitted_text": a, "valid": True} for a, d in esr001.TURN1_PAIRS}

    # Check tie failure in score_decisions.
    tie_logits = torch.zeros((4, max(cases[0].v1_id, cases[0].v2_id) + 5))
    tie_scores = esr001.score_decisions(tie_logits, cases)
    assert all(s.winner == "TIE" and not s.top1_matches_winner for s in tie_scores)

    def _mk(vault: str, case: esr001.RenderedCase) -> esr001.DecisionScore:
        vid = case.v1_id if vault == case.v1 else case.v2_id
        return esr001.DecisionScore(vault, 2.0, 1.0, 0.95, vid, True)

    # Case 0: full controlled success (clean rec, sibling case 2 rec, clean dis all right; opp flips; dis preserves).
    # Case 1: target patch fails to flip -> 0.
    # Case 2: disjoint control flips wrongly -> 0 (note case 2's clean rec IS right so case 0's sibling check passes).
    # Case 3: clean disjoint donor wrong -> 0.
    rec_clean = [_mk(c.receiver.expected_vault, c) for c in cases]
    dis_clean = [
        _mk(cases[0].disjoint_donor.expected_vault, cases[0]),
        _mk(cases[1].disjoint_donor.expected_vault, cases[1]),
        _mk(cases[2].disjoint_donor.expected_vault, cases[2]),
        _mk(cases[3].expected_opposite_vault, cases[3]),  # wrong clean disjoint donor on case 3
    ]
    opp_patched = [
        _mk(cases[0].expected_opposite_vault, cases[0]),  # flip ok
        _mk(cases[1].receiver.expected_vault, cases[1]),  # failed to flip
        _mk(cases[2].expected_opposite_vault, cases[2]),  # flip ok
        _mk(cases[3].expected_opposite_vault, cases[3]),  # flip ok
    ]
    dis_patched = [
        _mk(cases[0].receiver.expected_vault, cases[0]),  # preserve ok
        _mk(cases[1].receiver.expected_vault, cases[1]),  # preserve ok
        _mk(cases[2].expected_opposite_vault, cases[2]),  # control failed!
        _mk(cases[3].receiver.expected_vault, cases[3]),  # preserve ok
    ]

    summary, records = esr001.compute_split_metrics(
        [b], cases, turn1_table, rec_clean, dis_clean, opp_patched, dis_patched, n_resamples=50
    )
    assert [r["controlled_success"] for r in records] == [1, 0, 0, 0]
    assert summary["controlled_success_rate"] == 0.25
    assert esr001.controlled_success_rate_only(
        cases, rec_clean, dis_clean, opp_patched, dis_patched
    ) == 0.25


def test_end_to_end_pipeline_hooks_and_freeze_guards(qwen_tokenizer, verified_dataset, tmp_path: Path, monkeypatch):
    scored_ids, dev_bundles, test_bundles, dev_cases, test_cases = verified_dataset
    vocab_size = max(max(qwen_tokenizer.get_vocab().values()), max(scored_ids.values())) + 32
    torch.manual_seed(11)
    tiny_model = Qwen2ForCausalLM(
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

    small_dev_bundles = dev_bundles[:4]
    small_dev_cases = [c for c in dev_cases if c.bundle_id < 4]
    small_test_bundles = test_bundles[:4]
    small_test_cases = [c for c in test_cases if c.bundle_id < 4]

    # 1. Instrument hook checks and early-layer causal propagation on real Qwen2 blocks.
    hook_report = esr001.run_hook_checks(tiny_model, small_dev_cases, device, batch_size=8)
    assert hook_report["passed"] is True
    assert hook_report["noop_max_diff"] == 0.0
    assert hook_report["layer_last_you_isolation_max_diff"] == 0.0
    assert hook_report["layer_last_final_token_positive_max_diff"] == 0.0
    assert hook_report["suffix_clean_equivalence_max_diff"] == 0.0
    assert hook_report["suffix_patched_equivalence_max_diff"] == 0.0

    rec_ids = torch.tensor([c.receiver.input_ids for c in small_dev_cases[:2]])
    opp_ids = torch.tensor([c.receiver.input_ids for c in small_dev_cases[2:4]])
    you_idx = small_dev_cases[0].receiver.you_idx
    clean_logits, _ = esr001.forward_final_logits(tiny_model, rec_ids)
    _, opp_cap = esr001.forward_final_logits(
        tiny_model, opp_ids, capture_pos=you_idx, capture_layers=(0,)
    )
    patched_l0, _ = esr001.forward_final_logits(
        tiny_model, rec_ids, patch_layer=0, patch_pos=you_idx, donor_vecs=opp_cap[0]
    )
    assert float((clean_logits - patched_l0).abs().max().item()) > 0.0

    # 1b. Verify evaluate_all_patched_layers_fast is bit-for-bit identical to evaluate_patched_layer
    # even when accelerate's AlignDevicesHook is attached to every decoder block.
    hooked_model = Qwen2ForCausalLM(tiny_model.config).eval()
    hooked_model.load_state_dict(tiny_model.state_dict())
    for lyr in hooked_model.model.layers:
        add_hook_to_module(lyr, AlignDevicesHook(execution_device=device))
    assert hasattr(hooked_model.model.layers[0], "_old_forward")

    _, _, opp_bank, dis_bank = esr001.evaluate_clean_cases(
        hooked_model, small_dev_cases, device, capture_layers=(0, 1, 2), batch_size=8
    )
    fast_all = esr001.evaluate_all_patched_layers_fast(
        hooked_model, small_dev_cases, (0, 1, 2), opp_bank, dis_bank, device, batch_size=8
    )
    for l_idx in (0, 1, 2):
        ref_opp, ref_dis = esr001.evaluate_patched_layer(
            hooked_model, small_dev_cases, l_idx, opp_bank[l_idx], dis_bank[l_idx], device, batch_size=8
        )
        assert fast_all[l_idx][0] == ref_opp
        assert fast_all[l_idx][1] == ref_dis

    # 2. Failed smoke check still writes smoke.json before raising.
    fail_repo = tmp_path / "fail_smoke"
    _init_sha256_repo(fail_repo)
    with pytest.raises(RuntimeError, match="probability mass gate"):
        esr001.run_discover_stage(
            tiny_model, qwen_tokenizer, fail_repo, small_dev_bundles, small_dev_cases, device, torch.float32, batch_size=8
        )
    assert (fail_repo / esr001.RESULTS_REL_DIR / "smoke.json").is_file()

    # 3. Failed behavioral gate writes gate_failure.json and halts before discovery patching.
    gate_repo = tmp_path / "fail_gate"
    _init_sha256_repo(gate_repo)
    monkeypatch.setattr(esr001, "PROB_MASS_GATE", 0.0)
    with pytest.raises(RuntimeError, match="Behavioral gate failed"):
        esr001.run_discover_stage(
            tiny_model, qwen_tokenizer, gate_repo, small_dev_bundles, small_dev_cases, device, torch.float32, batch_size=8
        )
    assert (gate_repo / esr001.RESULTS_REL_DIR / "gate_failure.json").is_file()
    assert not (gate_repo / esr001.RESULTS_REL_DIR / "freeze_manifest.json").exists()

    # 4. SHA-1 repository is rejected.
    sha1_repo = tmp_path / "sha1_repo"
    sha1_repo.mkdir()
    subprocess.run(["git", "init", "-b", "main", "--object-format=sha1"], cwd=sha1_repo, check=True, capture_output=True)
    (sha1_repo / "SPEC.md").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "SPEC.md"], cwd=sha1_repo, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"], cwd=sha1_repo, check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="sha256"):
        esr001.git_info(sha1_repo)

    # 5. Full happy-path dry run: discover -> commit freeze -> test, plus all freeze-guard refusals.
    live_repo = tmp_path / "live_repo"
    _init_sha256_repo(live_repo)
    valid_t1 = {f"{a}_{d}": {"p_a": a, "p_b": d, "top1_id": 16, "emitted_text": a, "valid": True} for a, d in esr001.TURN1_PAIRS}
    monkeypatch.setattr(esr001, "evaluate_turn1_table", lambda *_args, **_kw: valid_t1)
    dry_spec = esr001.ExperimentSpec(
        experiment_id="ESR-007",
        model_id=esr001.MODEL_ID,
        model_revision=esr001.MODEL_REVISION,
        results_rel_dir=esr001.RESULTS_REL_DIR,
        dataset_seed=esr001.DATASET_SEED,
        bootstrap_seed=esr001.BOOTSTRAP_SEED,
        clean_acc_gate=0.0,
        protocol_version="1.3",
        turn2_preamble=esr001.EXPLICIT_WORLD_RULES_PREAMBLE,
    )

    manifest = esr001.run_discover_stage(
        tiny_model,
        qwen_tokenizer,
        live_repo,
        small_dev_bundles,
        small_dev_cases,
        device,
        torch.float32,
        batch_size=8,
        results_rel_dir=dry_spec.results_rel_dir,
        spec=dry_spec,
    )
    assert manifest["discovery"]["swept_layers"] == [0, 1, 2]
    assert set(manifest["discovery"]["layer_diagnostics"].keys()) == {"0", "1", "2"}
    assert manifest["discovery"]["excluded_final_layer"] == 3
    rel_out = dry_spec.results_rel_dir
    assert (live_repo / rel_out / "freeze_manifest.json").is_file()

    # Refusal A: uncommitted freeze_manifest.json (dirty tree).
    with pytest.raises(RuntimeError, match="dirty"):
        esr001.run_heldout_stage(
            tiny_model,
            live_repo,
            small_test_bundles,
            small_test_cases,
            device,
            torch.float32,
            batch_size=8,
            results_rel_dir=rel_out,
            spec=dry_spec,
        )

    subprocess.run(["git", "add", "results"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "freeze"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    freeze_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=live_repo, text=True).strip()

    # Happy-path held-out run succeeds once.
    heldout_res = esr001.run_heldout_stage(
        tiny_model,
        live_repo,
        small_test_bundles,
        small_test_cases,
        device,
        torch.float32,
        batch_size=8,
        results_rel_dir=rel_out,
        spec=dry_spec,
    )
    assert heldout_res["heldout"]["n_bundles"] == 4
    assert heldout_res["test_git"]["dirty"] is False
    assert (live_repo / rel_out / "heldout_summary.json").is_file()
    assert (live_repo / rel_out / "heldout_cases.jsonl").is_file()

    # Refusal B1: second held-out invocation rejected when files exist on disk.
    subprocess.run(["git", "add", "results"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "results"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    with pytest.raises(RuntimeError, match="already exists"):
        esr001.run_heldout_stage(
            tiny_model,
            live_repo,
            small_test_bundles,
            small_test_cases,
            device,
            torch.float32,
            batch_size=8,
            results_rel_dir=rel_out,
            spec=dry_spec,
        )

    # Refusal B2: committing deletion of held-out outputs still refuses a repeat test via Git history check.
    subprocess.run(
        ["git", "rm", f"{rel_out}/heldout_summary.json", f"{rel_out}/heldout_cases.jsonl"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "delete heldout"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    with pytest.raises(RuntimeError, match="appear in Git history"):
        esr001.verify_freeze_before_test(live_repo, results_rel_dir=rel_out)

    # Reset back to freeze_commit to test Refusals C and D without prior heldout history interfering.
    subprocess.run(["git", "reset", "--hard", freeze_commit], cwd=live_repo, check=True, capture_output=True)

    # Refusal C: deleting a guarded file (SPEC.md) after discovery is caught and rejected.
    subprocess.run(["git", "rm", "SPEC.md"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "delete guarded"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    with pytest.raises(RuntimeError, match="Guarded code or SPEC changed"):
        esr001.verify_freeze_before_test(live_repo, results_rel_dir=rel_out)

    # Reset to freeze_commit, then test Refusal D: rewriting freeze_manifest.json in a later commit is rejected.
    subprocess.run(["git", "reset", "--hard", freeze_commit], cwd=live_repo, check=True, capture_output=True)
    tampered = json.loads((live_repo / rel_out / "freeze_manifest.json").read_text(encoding="utf-8"))
    tampered["discovery"]["selected_layer"] = 2
    (live_repo / rel_out / "freeze_manifest.json").write_text(json.dumps(tampered) + "\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=live_repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "tamper manifest"],
        cwd=live_repo,
        check=True,
        capture_output=True,
    )
    with pytest.raises(RuntimeError, match="modified across multiple commits"):
        esr001.verify_freeze_before_test(live_repo, results_rel_dir=rel_out)
