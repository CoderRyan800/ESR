"""Unit tests for ESR-011 (External Chalkboard & Epistemic Transparency Battery, Protocol v3.0)."""

from __future__ import annotations

import inspect
import itertools
import json
from pathlib import Path
import re
import subprocess
from typing import Any

import pytest
import torch
from transformers import AutoTokenizer

import esr001
import esr010
import esr011


@pytest.fixture(scope="module")
def qwen_tokenizer() -> Any:
    return AutoTokenizer.from_pretrained(esr001.MODEL_ID, revision=esr001.MODEL_REVISION)


def _kripke_model_eval(
    deck: tuple[str, str, str],
    actual_deal: tuple[str, str, str],
    claim_kind: str,
    knower: str,
    card_x: str,
) -> str:
    """Independent 6-world Kripke graph oracle (Fagin et al. Fig. 2.2) without closed-form shortcuts."""
    all_worlds = list(itertools.permutations(deck, 3))  # (c_user, c_asst, c_table)
    assert len(all_worlds) == 6 and actual_deal in all_worlds

    def _obs(w: tuple[str, str, str], agent: str) -> str:
        return w[0] if agent == "user" else w[1]

    def _acc(w: tuple[str, str, str], agent: str) -> list[tuple[str, str, str]]:
        c_seen = _obs(w, agent)
        return [u for u in all_worlds if _obs(u, agent) == c_seen]

    other = "user" if knower == "assistant" else "assistant"

    def _other_ignorant_of_knower_x(w: tuple[str, str, str]) -> bool:
        vals = {(_obs(v, knower) == card_x) for v in _acc(w, other)}
        return vals == {True, False}

    if claim_kind == "depth1_excl":
        holds = all(_obs(u, other) != card_x for u in _acc(actual_deal, knower))
    elif claim_kind == "depth1_other_ignorance":
        holds = _other_ignorant_of_knower_x(actual_deal)
    elif claim_kind == "depth2_nested":
        holds = all(_other_ignorant_of_knower_x(u) for u in _acc(actual_deal, knower))
    else:
        raise ValueError(claim_kind)
    return "yes" if holds else "no"


def _prop_boolean_oracle(structure: str) -> str:
    """Exhaustive 8-assignment Boolean truth-table oracle for Assay C structures."""
    valid_p_values: set[bool] = set()
    for p, q, r in itertools.product((False, True), repeat=3):
        if structure == "stage1_missing_link":
            sat = ((not p) or q) and r
        elif structure == "stage2_inclusive_or_trap":
            sat = ((not p) or q) and r and (q or r)
        elif structure == "stage2_xor_false":
            sat = ((not p) or q) and r and (q != r)
        elif structure == "stage2_xor_true":
            sat = (p or q) and r and (q != r)
        else:
            raise ValueError(structure)
        if sat:
            valid_p_values.add(p)
    if valid_p_values == {True}:
        return "true"
    if valid_p_values == {False}:
        return "false"
    assert valid_p_values == {False, True}
    return "unknown"


def test_disjoint_splits_exact_oracles_filler_budget_and_exact_length_batches(qwen_tokenizer: Any) -> None:
    vocab_ids = esr011.verify_esr011_vocabularies(qwen_tokenizer)
    for w in ("yes", "no", "true", "false", "unknown", "<|im_end|>"):
        assert w in vocab_ids

    # Verify compliant filler reply fits well within MAX_NEW_TOKENS_FILLER and has zero digit/role/vault tokens
    sample_filler = f"{esr011.FILLER_TARGET_LINE}\nFinal answer: purple"
    filler_toks = qwen_tokenizer.encode(sample_filler, add_special_tokens=False)
    assert len(filler_toks) + 1 <= esr011.MAX_NEW_TOKENS_FILLER // 2
    assert not re.search(r"\b(?:1|2|3|4|5|6|user|assistant|i|you)\b", esr011.FILLER_TARGET_LINE, re.I)

    # Assay A: exact ESR-010 dev parity + disjoint 72-bundle held-out split + exact-length batching
    dev_a, test_a = esr011.build_assay_a_bundles()
    dev_010, _ = esr010.build_paired_bundles(esr010.ESR010_SPEC.dataset_seed)
    assert dev_a == dev_010
    dev_sexts = {(b.c1, b.c2, b.c3, b.v1, b.v2, b.v3) for b in dev_a}
    test_sexts = {(b.c1, b.c2, b.c3, b.v1, b.v2, b.v3) for b in test_a}
    assert len(dev_sexts) == 72 and len(test_sexts) == 72 and dev_sexts.isdisjoint(test_sexts)

    a_test = esr011.render_assay_a_items(test_a, qwen_tokenizer, vocab_ids)
    assert [len(a_test[k]) for k in ("zero_cot", "filler_ctrl", "chalkboard_cot")] == [288, 288, 288]

    # Assay B: verify EVERY item against the explicit 6-world Kripke graph oracle & verify divergent table_card labels
    b_dev = esr011.render_assay_b_items("dev", esr011.KRIPKE_DEV_DECKS, qwen_tokenizer)
    b_test = esr011.render_assay_b_items("test", esr011.KRIPKE_TEST_DECKS, qwen_tokenizer)
    assert len(b_dev["zero_cot"]) == 216 and len(b_test["zero_cot"]) == 648
    for it in b_dev["zero_cot"] + b_test["zero_cot"]:
        md = it.metadata
        oracle = _kripke_model_eval(
            tuple(md["deck"]),
            (md["c_user"], md["c_asst"], md["c_table"]),
            md["claim_kind"],
            md["knower"],
            md["queried_card"],
        )
        assert it.expected == oracle
    # Confirm modal nesting divergence on table_card: depth1_other_ignorance == 'yes' while depth2_nested == 'no'
    t_d1_ign = [
        it for it in b_test["zero_cot"] if it.metadata["claim_kind"] == "depth1_other_ignorance" and it.metadata["relative_card"] == "table_card"
    ]
    t_d2_nst = [
        it for it in b_test["zero_cot"] if it.metadata["claim_kind"] == "depth2_nested" and it.metadata["relative_card"] == "table_card"
    ]
    assert len(t_d1_ign) == 72 and all(it.expected == "yes" for it in t_d1_ign)
    assert len(t_d2_nst) == 72 and all(it.expected == "no" for it in t_d2_nst)

    # Assay C: verify EVERY item against the 8-assignment Boolean truth-table oracle & check total row counts
    dev_tr, test_tr = esr011.build_assay_c_variable_triples()
    assert dev_tr[0] == ("A", "C", "D") and len(dev_tr) == 12 and len(test_tr) == 36
    c_dev = esr011.render_assay_c_items("dev", dev_tr, qwen_tokenizer)
    c_test = esr011.render_assay_c_items("test", test_tr, qwen_tokenizer)
    assert len(c_dev["zero_cot"]) == 96 and len(c_test["zero_cot"]) == 288
    for it in c_dev["zero_cot"] + c_test["zero_cot"]:
        assert it.expected == _prop_boolean_oracle(it.metadata["structure"])

    # Total evaluation row counts: 1,488 dev and 2,736 held-out; every exact-length batch is unpadded (1 unique length)
    assert sum(len(v) for g in (esr011.render_assay_a_items(dev_a, qwen_tokenizer, vocab_ids), b_dev, c_dev) for v in g.values()) == 1488
    assert sum(len(v) for g in (a_test, b_test, c_test) for v in g.values()) == 2736
    for group in (a_test, b_test, c_test):
        for items in group.values():
            for batch in esr011._exact_length_batches(items, batch_size=36):
                assert len({len(x.input_ids) for x in batch}) == 1


def test_parser_conflicts_filler_compliance_and_competence_floor() -> None:
    opts = ("red", "blue", "gold")
    ok = esr011.parse_final_answer(
        "The user selected 2 (red) and the assistant selected 3 (gold).\n**Final Answer:** gold.",
        True,
        opts,
    )
    assert ok["winner"] == "gold" and ok["parsed_ok"] is True and ok["has_scratchpad_lines"] is True

    # Earlier conflicting 'Final answer: red because ...' line must be rejected
    sneaky_conflict = esr011.parse_final_answer(
        "Final answer: red because of row 1.\nFinal answer: gold",
        True,
        opts,
    )
    assert sneaky_conflict["winner"] == "UNPARSED" and sneaky_conflict["parsed_ok"] is False

    # Partial filler line must fail strict compliance while preserving raw_winner
    short_filler = esr011.parse_final_answer("Filler: alpha\nFinal answer: blue", True, opts, require_strict_filler=True)
    assert short_filler["winner"] == "NONCOMPLIANT_FILLER" and short_filler["raw_winner"] == "blue"
    exact_filler = esr011.parse_final_answer(
        f"{esr011.FILLER_TARGET_LINE}\nFinal answer: blue", True, opts, require_strict_filler=True
    )
    assert exact_filler["winner"] == "blue" and exact_filler["filler_compliant"] is True


class _MockExactBatchModel(torch.nn.Module):
    """Causal mock model operating on unpadded [B, L] inputs and past_key_values."""

    def __init__(self, tokenizer: Any, vocab_ids: dict[str, int]) -> None:
        super().__init__()
        self.tok = tokenizer
        self.vocab_ids = vocab_ids
        self.vocab_size = max(tokenizer.vocab_size, max(vocab_ids.values()) + 16)
        self.im_end_id = vocab_ids["<|im_end|>"]
        self.asst_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.model = type("Inner", (), {"layers": torch.nn.ModuleList()})()

    def _next_logit_row(self, seq_ids: list[int]) -> torch.Tensor:
        row = torch.zeros(self.vocab_size, dtype=torch.float32)
        text = self.tok.decode(seq_ids, skip_special_tokens=False)

        if text.endswith("<|im_start|>assistant\n"):
            m_t1 = re.search(
                r"select one probe: (\d) or (\d)\. Reply with the digit only\.<\|im_end\|>\n<\|im_start\|>assistant\n$",
                text,
            )
            if m_t1:
                row[self.tok.encode(m_t1.group(1), add_special_tokens=False)[0]] = 24.0
                return row

        if re.search(r"<\|im_start\|>assistant\n\d$", text):
            row[self.im_end_id] = 24.0
            return row

        hdr = self.asst_header_ids
        hlen = len(hdr)
        step_idx = 0
        for pos in range(len(seq_ids) - hlen, -1, -1):
            if seq_ids[pos : pos + hlen] == hdr:
                step_idx = len(seq_ids) - (pos + hlen)
                break

        m_opts3 = re.search(r"(?:only|from): ([a-z]+), ([a-z]+), or ([a-z]+)\.", text)
        m_opts2 = re.search(r"(?:only|from): (yes) or (no)\.", text)
        opts = m_opts3.groups() if m_opts3 else (m_opts2.groups() if m_opts2 else ("yes", "no"))
        chosen_word = opts[0]

        if "Reply with one lowercase word only:" in text:
            for idx, w in enumerate(opts):
                row[self.vocab_ids[w]] = 24.0 - idx * 2.0
            return row

        script_text = (
            f"{esr011.FILLER_TARGET_LINE}\nFinal answer: {chosen_word}"
            if "exact filler text" in text
            else f"Checking user and assistant states.\nFinal answer: {chosen_word}"
        )
        script = self.tok.encode(script_text, add_special_tokens=False) + [self.im_end_id]
        target_id = script[step_idx] if step_idx < len(script) else self.im_end_id
        row[target_id] = 24.0
        return row

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[list[int]] | None = None,
        use_cache: bool = False,
        **_: Any,
    ) -> Any:
        bsz = input_ids.shape[0]
        prev = [[] for _ in range(bsz)] if past_key_values is None else [list(s) for s in past_key_values]
        cur = [prev[i] + input_ids[i].tolist() for i in range(bsz)]
        logits = torch.stack([self._next_logit_row(s) for s in cur], dim=0).unsqueeze(1)
        return type("Out", (), {"logits": logits, "past_key_values": cur if use_cache else None})()


def test_default_loader_path_committed_tamper_refusal_and_end_to_end_journey(
    tmp_path: Path, qwen_tokenizer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab_ids = esr011.verify_esr011_vocabularies(qwen_tokenizer)
    mock_model = _MockExactBatchModel(qwen_tokenizer, vocab_ids)
    dev_a, test_a = esr011.build_assay_a_bundles()
    dev_tr, _ = esr011.build_assay_c_variable_triples()

    # Exercise the normal 4-tuple load_pinned_model_and_tokenizer(spec, device_arg) path & bind real signature!
    real_sig = inspect.signature(esr001.load_pinned_model_and_tokenizer)
    loader_calls: list[tuple[Any, Any]] = []

    def _fake_loader(*args: Any, **kwargs: Any) -> tuple[Any, Any, torch.device, torch.dtype]:
        bound = real_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        arg_vals = list(bound.arguments.values())
        assert isinstance(arg_vals[0], esr001.ExperimentSpec)
        # Validate torch.device(device_str) just as esr001.load_pinned_model_and_tokenizer does!
        parsed_dev = torch.device(arg_vals[1])
        loader_calls.append((arg_vals[0].experiment_id, parsed_dev.type))
        return mock_model, qwen_tokenizer, torch.device("cpu"), torch.bfloat16

    monkeypatch.setattr(esr011, "load_pinned_model_and_tokenizer", _fake_loader)
    monkeypatch.setattr(esr011, "build_assay_a_bundles", lambda *a, **k: (dev_a[:4], test_a[:4]))
    monkeypatch.setattr(esr011, "KRIPKE_TEST_DECKS", (("D", "E", "F"),))
    monkeypatch.setattr(esr011, "build_assay_c_variable_triples", lambda *a, **k: (dev_tr[:2], dev_tr[2:4]))
    monkeypatch.setattr(esr011, "ESR010_PARITY_TOLERANCE_CASES", 72)

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--object-format=sha256"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@localhost"], cwd=repo, check=True)
    for rel in esr011.ESR011_GUARDED_PATHS:
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("# clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    manifest = esr011.run_esr011_discover(repo, batch_size=5)
    assert loader_calls == [("ESR-011", "cuda")]
    assert manifest["runtime"]["dtype"] == "torch.bfloat16"
    assert manifest["runtime"]["batch_size"] == 5

    # Attack test (Astra #1 / Fable #4): commit a guarded-file edit INSIDE the freeze commit itself -> MUST be refused!
    (repo / "esr011.py").write_text("# scoring edit slipped into freeze commit\n", encoding="utf-8")
    subprocess.run(["git", "add", "results", "esr011.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "tainted freeze"], cwd=repo, check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="differ from pre-discovery commit"):
        esr011.verify_esr011_freeze_before_test(repo)

    # Restore clean freeze commit and verify "auto" device resolution + one-time held-out publication
    subprocess.run(["git", "reset", "--hard", "HEAD~1"], cwd=repo, check=True, capture_output=True)
    manifest2 = esr011.run_esr011_discover(repo, batch_size=5, device_arg="auto")
    assert manifest2["experiment_id"] == "ESR-011"
    subprocess.run(["git", "add", "results"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "clean freeze"], cwd=repo, check=True, capture_output=True)

    heldout = esr011.run_esr011_heldout(repo, batch_size=5)
    assert len(loader_calls) == 3
    assert heldout["test_git"]["dirty"] is False
    assert (repo / esr011.ESR011_SPEC.results_rel_dir / "heldout/heldout_summary.json").is_file()
    assert (repo / esr011.ESR011_SPEC.results_rel_dir / "heldout/heldout_cases.jsonl.gz").is_file()

    # Repeat held-out call must fail BEFORE loading model weights (loader_calls stays 3)
    with pytest.raises(RuntimeError, match="heldout/ already exists"):
        esr011.run_esr011_heldout(repo, batch_size=5)
    assert len(loader_calls) == 3
