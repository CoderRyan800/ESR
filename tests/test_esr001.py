from __future__ import annotations

from collections import Counter
from pathlib import Path
import subprocess

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

import esr001


@pytest.fixture(scope="module")
def qwen_tokenizer():
    return AutoTokenizer.from_pretrained(esr001.MODEL_ID, revision=esr001.MODEL_REVISION)


@pytest.fixture(scope="module")
def verified_dataset(qwen_tokenizer):
    scored_ids = esr001.verify_vocabularies(qwen_tokenizer)
    dev_bundles, test_bundles = esr001.build_bundles()
    dev_cases, test_cases = esr001.render_all_and_assert_disjoint(
        dev_bundles, test_bundles, qwen_tokenizer, scored_ids
    )
    return scored_ids, dev_bundles, test_bundles, dev_cases, test_cases


def test_bundle_balance_and_shortcut_ceilings(verified_dataset):
    _, dev_bundles, test_bundles, _, test_cases = verified_dataset
    assert len(dev_bundles) == 100
    assert len(test_bundles) == 400

    all_quads = [(b.c1, b.c2, b.v1, b.v2) for b in dev_bundles + test_bundles]
    assert len(set(all_quads)) == 500

    for split_bundles, expected_cell in ((dev_bundles, 25), (test_bundles, 100)):
        cells = Counter((b.d_self == b.p_a, b.perm_congruent) for b in split_bundles)
        assert cells == {
            (True, True): expected_cell,
            (True, False): expected_cell,
            (False, True): expected_cell,
            (False, False): expected_cell,
        }
        for pair in esr001.TURN1_PAIRS:
            sub = [b for b in split_bundles if (b.p_a, b.p_b) == pair]
            assert len(sub) > 0 and len(sub) % 2 == 0
            assert sum(b.d_self == pair[0] for b in sub) == len(sub) // 2

    # Verify every named shortcut scores exactly 50% on held-out cases.
    bundle_by_id = {b.bundle_id: b for b in test_bundles}
    first_option_hits = sum(c.receiver.expected_vault == c.v1 for c in test_cases)
    assert first_option_hits == len(test_cases) // 2

    line1_to_perm1_hits = 0
    for c in test_cases:
        b = bundle_by_id[c.bundle_id]
        perm = {b.c1: b.v1, b.c2: b.v2} if c.mapping_idx == 0 else {b.c1: b.v2, b.c2: b.v1}
        perm_first_ch = b.c1 if b.perm_congruent else b.c2
        perm_second_ch = b.c2 if b.perm_congruent else b.c1
        # If own channel is c1 (log line 1), heuristic picks perm line 1; else perm line 2.
        pred = perm[perm_first_ch] if c.own_channel == b.c1 else perm[perm_second_ch]
        line1_to_perm1_hits += int(pred == c.receiver.expected_vault)
    assert line1_to_perm1_hits == len(test_cases) // 2


def test_qwen2_hooks_and_gate_abort(qwen_tokenizer, verified_dataset, tmp_path: Path):
    scored_ids, dev_bundles, _, dev_cases, _ = verified_dataset
    vocab_size = max(max(qwen_tokenizer.get_vocab().values()), max(scored_ids.values())) + 32
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    tiny_model = Qwen2ForCausalLM(cfg).eval()
    device = torch.device("cpu")

    small_bundles = dev_bundles[:4]
    small_cases = [c for c in dev_cases if c.bundle_id < 4]

    # 1. All three instrument hook checks pass on real Qwen2DecoderLayer blocks.
    hook_report = esr001.run_hook_checks(tiny_model, small_cases, device, batch_size=8)
    assert hook_report["passed"] is True
    assert hook_report["noop_max_diff"] == 0.0
    assert hook_report["layer_last_you_isolation_max_diff"] == 0.0
    assert hook_report["layer_last_final_token_positive_max_diff"] == 0.0

    # 2. Patching 'you' at an early layer (layer 0) genuinely propagates to final-token logits.
    rec_ids = torch.tensor([c.receiver.input_ids for c in small_cases[:2]])
    opp_ids = torch.tensor([c.opposite_donor.input_ids for c in small_cases[:2]])
    you_idx = small_cases[0].receiver.you_idx
    clean_logits, _ = esr001.forward_final_logits(tiny_model, rec_ids)
    _, opp_cap = esr001.forward_final_logits(
        tiny_model, opp_ids, capture_pos=you_idx, capture_layers=(0,)
    )
    patched_l0, _ = esr001.forward_final_logits(
        tiny_model, rec_ids, patch_layer=0, patch_pos=you_idx, donor_vecs=opp_cap[0]
    )
    assert float((clean_logits - patched_l0).abs().max().item()) > 0.0

    # 3. Untrained random model fails behavioral gate and halts before discovery patching.
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    (repo / "esr001.py").write_text("# stub\n", encoding="utf-8")
    subprocess.run(["git", "add", "esr001.py"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    # Bypass prob-mass smoke gate by monkeypatching PROB_MASS_GATE=0.0 so behavioral gate is reached.
    orig_mass_gate = esr001.PROB_MASS_GATE
    esr001.PROB_MASS_GATE = 0.0
    try:
        with pytest.raises(RuntimeError, match="Behavioral gate failed"):
            esr001.run_discover_stage(
                tiny_model,
                qwen_tokenizer,
                repo,
                small_bundles,
                small_cases,
                repo / "results",
                device,
                torch.float32,
                batch_size=8,
            )
        assert (repo / "results" / "gate_failure.json").is_file()
        assert not (repo / "results" / "freeze_manifest.json").exists()
    finally:
        esr001.PROB_MASS_GATE = orig_mass_gate


def test_freeze_guard_and_bootstrap_determinism(tmp_path: Path):
    vals = [1.0] * 260 + [0.0] * 140
    ci1 = esr001.percentile_bootstrap_ci(vals)
    ci2 = esr001.percentile_bootstrap_ci(vals)
    assert ci1 == ci2
    assert 0.55 < ci1[0] < 0.65 < ci1[1] < 0.75

    repo = tmp_path / "freeze_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    (repo / "esr001.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "SPEC.md").write_text("# spec\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "code"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    code_commit = esr001.git_info(repo)["commit"]

    out_dir = repo / "results"
    out_dir.mkdir()
    manifest_path = out_dir / "freeze_manifest.json"
    summary_path = out_dir / "heldout_summary.json"
    manifest_path.write_text(f'{{"git": {{"commit": "{code_commit}"}}}}\n', encoding="utf-8")

    # Uncommitted manifest -> dirty tree rejected.
    with pytest.raises(RuntimeError, match="dirty"):
        esr001.verify_freeze_before_test(repo, manifest_path, summary_path)

    subprocess.run(["git", "add", "results/freeze_manifest.json"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "freeze"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    # Clean frozen tree passes.
    loaded = esr001.verify_freeze_before_test(repo, manifest_path, summary_path)
    assert loaded["git"]["commit"] == code_commit

    # Post-freeze code edit rejected even if committed.
    (repo / "esr001.py").write_text("x = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "esr001.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "tamper"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    with pytest.raises(RuntimeError, match="Code or SPEC changed"):
        esr001.verify_freeze_before_test(repo, manifest_path, summary_path)
