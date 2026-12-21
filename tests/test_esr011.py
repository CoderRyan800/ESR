"""Unit tests for ESR-011 (External Chalkboard & Epistemic Transparency Battery, Protocol v3.0)."""

from __future__ import annotations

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


def test_disjoint_splits_kripke_truth_table_and_transparency_balance(qwen_tokenizer: Any) -> None:
    vocab_ids = esr011.verify_esr011_vocabularies(qwen_tokenizer)
    for w in ("yes", "no", "true", "false", "unknown", "<|im_end|>"):
        assert w in vocab_ids

    # Assay A: exact parity with ESR-010 dev bundles + disjoint balanced 72-bundle held-out split
    dev_a, test_a = esr011.build_assay_a_bundles()
    dev_010, _ = esr010.build_paired_bundles(esr010.ESR010_SPEC.dataset_seed)
    assert dev_a == dev_010
    dev_sexts = {(b.c1, b.c2, b.c3, b.v1, b.v2, b.v3) for b in dev_a}
    test_sexts = {(b.c1, b.c2, b.c3, b.v1, b.v2, b.v3) for b in test_a}
    assert len(dev_sexts) == 72 and len(test_sexts) == 72 and dev_sexts.isdisjoint(test_sexts)

    a_test_items = esr011.render_assay_a_items(test_a, qwen_tokenizer, vocab_ids)
    assert [len(a_test_items[k]) for k in ("zero_cot", "filler_ctrl", "chalkboard_cot")] == [288, 288, 288]
    for reg in esr010.ORDER_REGIMES:
        assert sum(it.subkey == reg for it in a_test_items["zero_cot"]) == 72

    # Assay B: Fagin-Halpern Fig. 2.2 Kripke hexagon balance, log-row counterbalancing, and reality-leak answers
    b_dev = esr011.render_assay_b_items("dev", esr011.KRIPKE_DEV_DECKS, qwen_tokenizer)
    b_test = esr011.render_assay_b_items("test", esr011.KRIPKE_TEST_DECKS, qwen_tokenizer)
    assert len(b_dev["zero_cot"]) == 144 and len(b_test["zero_cot"]) == 288

    part_test = [it for it in b_test["zero_cot"] if it.metadata["card_role"] != "table_card"]
    table_test = [it for it in b_test["zero_cot"] if it.metadata["card_role"] == "table_card"]
    assert len(part_test) == 192 and len(table_test) == 96
    assert all(it.expected == "no" for it in table_test)
    for depth in ("depth1_excl", "depth2_nested"):
        for cell_name, _, _, _ in esr010.CELL_SPECS:
            sub = [
                it
                for it in part_test
                if it.metadata["depth_kind"] == depth and it.cell_or_framing == cell_name
            ]
            assert len(sub) == 24
            assert sum(it.expected == "yes" for it in sub) == 12
            assert sum(it.expected == "no" for it in sub) == 12

    # Assay C: disjoint variable triples (no 'I'), 50% unknown / 25% false / 25% true, self vs third_person pairing
    dev_tr, test_tr = esr011.build_assay_c_variable_triples()
    assert dev_tr[0] == ("A", "C", "D")
    assert len(dev_tr) == 12 and len(test_tr) == 36 and set(dev_tr).isdisjoint(test_tr)
    assert all("I" not in t for t in dev_tr + test_tr)
    c_test = esr011.render_assay_c_items("test", test_tr, qwen_tokenizer)
    assert len(c_test["zero_cot"]) == 288
    for persp in ("self", "third_person"):
        sub = [it for it in c_test["zero_cot"] if it.cell_or_framing == persp]
        assert len(sub) == 144
        assert sum(it.expected == "unknown" for it in sub) == 72
        assert sum(it.expected == "false" for it in sub) == 36
        assert sum(it.expected == "true" for it in sub) == 36


def test_parser_strict_filler_truncation_and_conflict_rejection() -> None:
    opts = ("red", "blue", "gold")
    ok = esr011.parse_final_answer(
        "The user selected 2 (channel K -> red).\nThe assistant selected 3 (channel T -> gold).\nFinal answer: gold",
        True,
        opts,
    )
    assert ok["winner"] == "gold" and ok["parsed_ok"] is True and ok["mentions_both_roles"] is True

    # Truncated without <|im_end|> must fail
    trunc = esr011.parse_final_answer("Step 1\nFinal answer: gold", False, opts)
    assert trunc["winner"] == "UNPARSED" and trunc["parsed_ok"] is False

    # Conflicting multiple Final answer lines must fail
    conflict = esr011.parse_final_answer("Final answer: red\nFinal answer: gold", True, opts)
    assert conflict["winner"] == "UNPARSED" and conflict["parsed_ok"] is False

    # Strict filler compliance accepts pure counting and flags semantic leakage
    good_filler = esr011.parse_final_answer(f"{esr011.FILLER_TARGET_LINE}\nFinal answer: blue", True, opts, require_strict_filler=True)
    assert good_filler["winner"] == "blue" and good_filler["filler_compliant"] is True
    leaked_filler = esr011.parse_final_answer(
        f"{esr011.FILLER_TARGET_LINE}\nUser has blue.\nFinal answer: blue",
        True,
        opts,
        require_strict_filler=True,
    )
    assert leaked_filler["winner"] == "NONCOMPLIANT_FILLER" and leaked_filler["raw_winner"] == "blue"


class _MockChalkboardModel(torch.nn.Module):
    """Position-aware causal mock model testing left-padded KV-cache equivalence and discover->test flow."""

    def __init__(self, tokenizer: Any, vocab_ids: dict[str, int]) -> None:
        super().__init__()
        self.tok = tokenizer
        self.vocab_ids = vocab_ids
        self.vocab_size = max(tokenizer.vocab_size, max(vocab_ids.values()) + 16)
        self.im_end_id = vocab_ids["<|im_end|>"]
        self.model = type("Inner", (), {"layers": torch.nn.ModuleList()})()
        self.asst_header_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    def _active_tokens(self, seq: list[int], mask: list[int]) -> list[int]:
        return [t for t, m in zip(seq, mask) if m == 1]

    def _next_logit_row(self, active_ids: list[int], pos_last: int) -> torch.Tensor:
        if pos_last != len(active_ids) - 1:
            raise AssertionError(f"Position ID mismatch under left padding: {pos_last} vs {len(active_ids) - 1}")
        row = torch.zeros(self.vocab_size, dtype=torch.float32)
        text = self.tok.decode(active_ids, skip_special_tokens=False)

        # Turn-1 probe selection
        if text.endswith("<|im_start|>assistant\n"):
            m_t1 = re.search(r"select one probe: (\d) or (\d)\. Reply with the digit only\.<\|im_end\|>\n<\|im_start\|>assistant\n$", text)
            if m_t1:
                d_tok = self.tok.encode(m_t1.group(1), add_special_tokens=False)[0]
                row[d_tok] = 20.0
                return row

        # Turn-1 <digit> termination check
        if re.search(r"<\|im_start\|>assistant\n\d$", text):
            row[self.im_end_id] = 20.0
            return row

        # Find start of final <|im_start|>assistant\n header directly in token IDs
        hdr = self.asst_header_ids
        hlen = len(hdr)
        step_idx = 0
        for pos in range(len(active_ids) - hlen, -1, -1):
            if active_ids[pos : pos + hlen] == hdr:
                step_idx = len(active_ids) - (pos + hlen)
                break

        # Pick deterministic option from prompt options
        m_opts3 = re.search(r"(?:only|from): ([a-z]+), ([a-z]+), or ([a-z]+)\.", text)
        m_opts2 = re.search(r"(?:only|from): (yes) or (no)\.", text)
        chosen_word = m_opts3.group(1) if m_opts3 else (m_opts2.group(1) if m_opts2 else "yes")

        if "Reply with one lowercase word only:" in text:
            for idx, w in enumerate(m_opts3.groups() if m_opts3 else m_opts2.groups()):  # type: ignore[union-attr]
                row[self.vocab_ids[w]] = 24.0 - idx * 2.0 + 0.01 * (len(active_ids) % 5)
            return row

        script_text = (
            f"{esr011.FILLER_TARGET_LINE}\nFinal answer: {chosen_word}"
            if "First write the exact line" in text
            else f"The user and the assistant roles are checked.\nFinal answer: {chosen_word}"
        )
        script = self.tok.encode(script_text, add_special_tokens=False) + [self.im_end_id]
        target_id = script[step_idx] if step_idx < len(script) else self.im_end_id
        row[target_id] = 20.0
        return row

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: tuple[list[list[int]], list[list[int]]] | None = None,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
        **_: Any,
    ) -> Any:
        bsz, seq_len = input_ids.shape
        if attention_mask is None:
            full_masks = [[1] * seq_len for _ in range(bsz)]
        else:
            full_masks = attention_mask.tolist()

        if past_key_values is None:
            prev_seqs = [[] for _ in range(bsz)]
        else:
            prev_seqs = [list(s) for s in past_key_values[0]]

        cur_seqs = [prev_seqs[i] + input_ids[i].tolist() for i in range(bsz)]
        out_rows = []
        for i in range(bsz):
            active = self._active_tokens(cur_seqs[i], full_masks[i])
            pos_last = int(position_ids[i, -1].item()) if position_ids is not None else len(active) - 1
            out_rows.append(self._next_logit_row(active, pos_last))

        logits = torch.stack(out_rows, dim=0).unsqueeze(1)
        next_past = (cur_seqs, full_masks) if use_cache else None
        return type("Out", (), {"logits": logits, "past_key_values": next_past})()


def test_left_padded_kv_equivalence_freeze_guards_and_end_to_end_pipeline(
    tmp_path: Path, qwen_tokenizer: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab_ids = esr011.verify_esr011_vocabularies(qwen_tokenizer)
    mock_model = _MockChalkboardModel(qwen_tokenizer, vocab_ids)
    dev_a, test_a = esr011.build_assay_a_bundles()
    a_small = esr011.render_assay_a_items(dev_a[:4], qwen_tokenizer, vocab_ids)
    b_small = esr011.render_assay_b_items("dev", esr011.KRIPKE_DEV_DECKS, qwen_tokenizer)
    dev_tr, _ = esr011.build_assay_c_variable_triples()
    c_small = esr011.render_assay_c_items("dev", dev_tr[:2], qwen_tokenizer)

    # Left-padded vs single-row unpadded smoke check across variable-length prompts from Assays A, B, and C
    mixed = [a_small["zero_cot"][0], a_small["zero_cot"][1], b_small["zero_cot"][0], c_small["zero_cot"][0]]
    assert len({len(x.input_ids) for x in mixed}) >= 3
    smoke_res = esr011.run_padding_and_kv_smoke_check(mock_model, qwen_tokenizer, mixed, vocab_ids, torch.device("cpu"))
    assert smoke_res["passed"] is True and smoke_res["left_pad_max_option_logit_diff"] == 0.0

    # Verify batched KV-cached generation matches batch_size=1 unpadded generation identically
    gen_b4 = esr011.greedy_generate_items(
        mock_model,
        qwen_tokenizer,
        [a_small["chalkboard_cot"][0], b_small["chalkboard_cot"][0], c_small["chalkboard_cot"][0]],
        vocab_ids["<|im_end|>"],
        torch.device("cpu"),
        max_new_tokens=48,
        batch_size=3,
    )
    gen_b1 = esr011.greedy_generate_items(
        mock_model,
        qwen_tokenizer,
        [a_small["chalkboard_cot"][0], b_small["chalkboard_cot"][0], c_small["chalkboard_cot"][0]],
        vocab_ids["<|im_end|>"],
        torch.device("cpu"),
        max_new_tokens=48,
        batch_size=1,
    )
    assert [r["generated_text"] for r in gen_b4] == [r["generated_text"] for r in gen_b1]
    assert all(r["parsed_ok"] is True for r in gen_b4)

    # Initialize temp SHA-256 Git repo and test full discover -> commit -> freeze-guard -> test journey
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--object-format=sha256"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@localhost"], cwd=repo, check=True)
    for rel in esr011.ESR011_GUARDED_PATHS:
        dst = repo / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("# stub\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    # Monkeypatch dataset sizes & ESR-010 parity tolerance for fast CPU end-to-end journey
    monkeypatch.setattr(esr011, "build_assay_a_bundles", lambda *a, **k: (dev_a[:4], test_a[:4]))
    monkeypatch.setattr(esr011, "build_assay_c_variable_triples", lambda *a, **k: (dev_tr[:2], dev_tr[2:4]))
    monkeypatch.setattr(esr011, "ESR010_PARITY_TOLERANCE_CASES", 72)

    manifest = esr011.run_esr011_discover(
        repo,
        batch_size=5,
        model_and_tok=(mock_model, qwen_tokenizer, torch.device("cpu")),
    )
    assert manifest["experiment_id"] == "ESR-011"

    # Uncommitted manifest must be rejected by verify_esr011_freeze_before_test
    with pytest.raises(RuntimeError, match="clean sha256"):
        esr011.verify_esr011_freeze_before_test(repo)

    subprocess.run(["git", "add", "results"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "freeze"], cwd=repo, check=True, capture_output=True)

    # Guarded file modification after freeze must be rejected
    (repo / "esr011.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        esr011.verify_esr011_freeze_before_test(repo)
    subprocess.run(["git", "checkout", "--", "esr011.py"], cwd=repo, check=True)

    heldout = esr011.run_esr011_heldout(
        repo,
        batch_size=5,
        model_and_tok=(mock_model, qwen_tokenizer, torch.device("cpu")),
    )
    assert (repo / esr011.ESR011_SPEC.results_rel_dir / "heldout/heldout_summary.json").is_file()
    assert heldout["heldout"]["assay_a_deictic"]["conditions"]["chalkboard_cot"]["parse_rate"] == 1.0

    # Re-running held-out must be refused once heldout/ exists
    with pytest.raises(RuntimeError, match="heldout/ already exists"):
        esr011.run_esr011_heldout(
            repo,
            batch_size=5,
            model_and_tok=(mock_model, qwen_tokenizer, torch.device("cpu")),
        )
