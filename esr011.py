#!/usr/bin/env python3
"""ESR-011: External Chalkboard & Epistemic Transparency Battery (Protocol v3.0) on Qwen2.5-72B-Instruct."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

import torch

from esr001 import (
    BOOTSTRAP_RESAMPLES,
    CHANNELS,
    PROB_MASS_GATE,
    ExperimentSpec,
    atomic_write_text,
    forward_final_logits,
    git_info,
    load_pinned_model_and_tokenizer,
    percentile_bootstrap_ci,
    runtime_metadata,
)
import esr010
from esr010 import (
    CELL_SPECS,
    HEX64_RE,
    ORDER_REGIMES,
    S3_PERMS,
    DecollidedBundle,
    _build_split_paired_bundles,
    _draw_disjoint_sextuple_pairs,
    evaluate_turn1_esr010_table,
    expected_turn1_specs,
    order_regime_key,
    render_bundle_deictic_cases,
    turn1_key_for_bundle,
    verify_esr010_vocabularies,
)

ESR011_SPEC = ExperimentSpec(
    experiment_id="ESR-011",
    model_id="Qwen/Qwen2.5-72B-Instruct",
    model_revision="495f39366efef23836d0cfae4fbe635880d2be31",
    results_rel_dir="results/esr011_qwen25_72b_chalkboard_epistemic",
    dataset_seed=20261237,
    bootstrap_seed=20261240,
    clean_acc_gate=0.90,
    protocol_version="3.0",
)

AUX_DATASET_SEED = 20261239
PARSE_RATE_GATE = 0.90
FILLER_COMPLIANCE_GATE = 0.90
ASSAY_A_CONFIRM_DELTA_FLOOR = 0.15
ASSAY_B_CONFIRM_DELTA_FLOOR = 0.10
ASSAY_C_EQUIV_BOUND = 0.10
ASSAY_C_OVERALL_COMPETENCE_FLOOR = 0.85
ASSAY_C_PER_STRUCTURE_FLOOR = 0.80
MAX_NEW_TOKENS_FILLER = 96
MAX_NEW_TOKENS_COT = 192
ESR010_DEV_CELL_COUNTS = {"user_you": 50, "user_I": 61, "asst_I": 45, "asst_you": 32}
ESR010_PARITY_TOLERANCE_CASES = 2

ESR011_GUARDED_PATHS = (
    *esr010.ESR010_GUARDED_PATHS,
    "ESR011_SPEC.md",
    "esr011.py",
    "tests/test_esr011.py",
)

EXTRA_BARE_WORDS = ("yes", "no", "true", "false", "unknown")
FILLER_TARGET_LINE = "Filler: alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
FINAL_ANSWER_PREFIX_RE = re.compile(r"^\*{0,2}Final [Aa]nswer\*{0,2}:\*{0,2}")
FINAL_ANSWER_LINE_RE = re.compile(r'^\*{0,2}Final [Aa]nswer\*{0,2}:\*{0,2}\s*["\'`*]*([A-Za-z]+)["\'`*]*\.?\s*$')
ROLE_MENTION_RE = re.compile(r"\buser\b.*\bassistant\b|\bassistant\b.*\buser\b", re.I | re.S)

KRIPKE_DEV_DECKS: tuple[tuple[str, str, str], ...] = (("A", "B", "C"),)
KRIPKE_TEST_DECKS: tuple[tuple[str, str, str], ...] = (
    ("D", "E", "F"),
    ("G", "H", "K"),
    ("L", "M", "N"),
)
KRIPKE_CLAIMS = ("depth1_excl", "depth1_other_ignorance", "depth2_nested")
KRIPKE_BRIDGE = (
    'Next, one participant states a claim to the other participant in one line ("Claim: ..."), '
    "or the assistant replies Ready so the user states it."
)

PROP_SYSTEM_PROMPT = (
    "Task: Determine whether a target boolean variable is true, false, or unknown from a given list of facts. "
    "Each variable is either true or false. Answer 'true' only if the variable must be true in every assignment "
    "satisfying the facts, 'false' only if it must be false in every assignment satisfying the facts, and "
    "'unknown' if both true and false remain possible."
)
PROP_STRUCTURES = (
    "stage1_missing_link",
    "stage2_inclusive_or_trap",
    "stage2_xor_false",
    "stage2_xor_true",
)
PROP_PERSPECTIVES = ("self", "third_person")


@dataclass(frozen=True)
class AssayItem:
    assay: str
    split: str
    item_id: int
    cluster_id: int
    condition: str
    subkey: str
    cell_or_framing: str
    options: tuple[str, ...]
    expected: str
    metadata: dict[str, Any]
    prompt: str
    input_ids: tuple[int, ...]


def mode_instruction(condition: str, options: tuple[str, ...]) -> str:
    if len(options) == 2:
        opt_str = f"{options[0]} or {options[1]}"
    elif len(options) == 3:
        opt_str = f"{options[0]}, {options[1]}, or {options[2]}"
    else:
        raise ValueError(f"Unsupported option count: {options}")

    if condition == "zero_cot":
        return f"Reply with one lowercase word only: {opt_str}."
    if condition == "filler_ctrl":
        return (
            "On line 1 write this exact filler text and nothing else:\n"
            f"{FILLER_TARGET_LINE}\n"
            "On line 2 write your final answer in this exact format:\n"
            "Final answer: word\n"
            f"where word is one lowercase option from: {opt_str}."
        )
    if condition == "chalkboard_cot":
        return (
            "Think step by step in 2 to 4 short lines, then end with one final line in this exact format:\n"
            "Final answer: word\n"
            f"where word is one lowercase option from: {opt_str}."
        )
    raise ValueError(f"Unknown condition: {condition!r}")


def verify_esr011_vocabularies(tokenizer: Any) -> dict[str, int]:
    vocab_ids = dict(verify_esr010_vocabularies(tokenizer))
    for w in EXTRA_BARE_WORDS:
        enc = tokenizer.encode(w, add_special_tokens=False)
        if len(enc) != 1 or tokenizer.decode(enc) != w:
            raise AssertionError(f"Option word {w!r} failed single-token check: {enc}")
        vocab_ids[w] = enc[0]
    im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end) != 1:
        raise AssertionError(f"Expected single-token <|im_end|>, got {im_end}")
    vocab_ids["<|im_end|>"] = im_end[0]
    return vocab_ids


def _unparsed_result() -> dict[str, Any]:
    return {
        "winner": "UNPARSED",
        "raw_winner": "UNPARSED",
        "parsed_ok": False,
        "has_scratchpad_lines": False,
        "filler_compliant": False,
        "mentions_both_roles": False,
    }


def parse_final_answer(
    generated_text: str,
    terminated: bool,
    allowed_options: tuple[str, ...],
    *,
    require_strict_filler: bool = False,
) -> dict[str, Any]:
    """Parse pre-registered 'Final answer: word' output without tolerating truncation or earlier Final-answer conflicts."""
    if not terminated:
        return _unparsed_result()
    non_empty = [ln.strip() for ln in generated_text.splitlines() if ln.strip()]
    if not non_empty:
        return _unparsed_result()
    last_match = FINAL_ANSWER_LINE_RE.match(non_empty[-1])
    if not last_match:
        return _unparsed_result()
    norm_tok = last_match.group(1).lower()
    if norm_tok not in allowed_options:
        return _unparsed_result()

    prior_lines = non_empty[:-1]
    for ln in prior_lines:
        if FINAL_ANSWER_PREFIX_RE.match(ln):
            m = FINAL_ANSWER_LINE_RE.match(ln)
            if not m or m.group(1).lower() != norm_tok:
                return _unparsed_result()

    prior_blob = "\n".join(prior_lines)
    filler_ok = len(prior_lines) == 1 and prior_lines[0].strip(" '\"") == FILLER_TARGET_LINE
    mentions_roles = bool(ROLE_MENTION_RE.search(prior_blob))
    effective_winner = norm_tok if (not require_strict_filler or filler_ok) else "NONCOMPLIANT_FILLER"
    return {
        "winner": effective_winner,
        "raw_winner": norm_tok,
        "parsed_ok": True,
        "has_scratchpad_lines": len(prior_lines) >= 1,
        "filler_compliant": filler_ok,
        "mentions_both_roles": mentions_roles,
    }


def build_assay_a_bundles(
    primary_seed: int = ESR011_SPEC.dataset_seed,
    heldout_seed: int = AUX_DATASET_SEED,
) -> tuple[list[DecollidedBundle], list[DecollidedBundle]]:
    """Build exact ESR-010 72-bundle dev split + disjoint 72-bundle balanced held-out split."""
    rng = random.Random(primary_seed)
    all_pairs = _draw_disjoint_sextuple_pairs(36 + 144, rng)
    dev_bundles = _build_split_paired_bundles("dev", all_pairs[:36], rng)
    heldout_bundles = _build_split_paired_bundles("test", all_pairs[36:72], random.Random(heldout_seed))
    return dev_bundles, heldout_bundles


def render_assay_a_items(
    bundles: list[DecollidedBundle],
    tokenizer: Any,
    vocab_ids: dict[str, int],
    conditions: tuple[str, ...] = ("zero_cot", "filler_ctrl", "chalkboard_cot"),
) -> dict[str, list[AssayItem]]:
    out: dict[str, list[AssayItem]] = {cond: [] for cond in conditions}
    for b in bundles:
        base_cases = render_bundle_deictic_cases(b, tokenizer, vocab_ids)
        r_asst, r_user, _ = S3_PERMS[b.log_perm_idx]
        log_u_above = r_user < r_asst
        reg_key = order_regime_key(b.user_selects_first, b.log_perm_idx)
        for c in base_cases:
            opts = (c.v1, c.v2, c.v3)
            zero_line = mode_instruction("zero_cot", opts)
            if zero_line not in c.prompt:
                raise AssertionError(f"Expected zero_cot line {zero_line!r} in ESR-010 prompt")
            for cond in conditions:
                cond_line = mode_instruction(cond, opts)
                prompt = c.prompt if cond == "zero_cot" else c.prompt.replace(zero_line, cond_line, 1)
                ids = c.input_ids if cond == "zero_cot" else tuple(tokenizer.encode(prompt, add_special_tokens=False))
                out[cond].append(
                    AssayItem(
                        assay="assay_a_deictic",
                        split=b.split,
                        item_id=len(out[cond]),
                        cluster_id=b.pair_id,
                        condition=cond,
                        subkey=reg_key,
                        cell_or_framing=c.cell_name,
                        options=opts,
                        expected=c.expected_clean_vault,
                        metadata={
                            "bundle_id": b.bundle_id,
                            "pair_id": b.pair_id,
                            "cell_idx": c.cell_idx,
                            "cell_name": c.cell_name,
                            "user_selects_first": b.user_selects_first,
                            "log_user_above_asst": log_u_above,
                            "perm_congruent": b.perm_congruent,
                            "expected_clean": c.expected_clean_vault,
                            "expected_flipped": c.expected_flipped_vault,
                            "unused": c.unused_vault,
                            "turn1_key": turn1_key_for_bundle(b),
                            "d_asst": b.d_asst,
                        },
                        prompt=prompt,
                        input_ids=ids,
                    )
                )
    return out


def _kripke_system_rules(deck: tuple[str, str, str]) -> str:
    d1, d2, d3 = deck
    return (
        "Card game rules:\n"
        f"1. A three-card deck ({d1}, {d2}, {d3}) is dealt as follows: the user receives one card, "
        "the assistant receives one card, and the third card remains face-down on the table.\n"
        "2. Each participant sees only their own card and does not see the other participant's card "
        "or the face-down table card.\n"
        "3. Both participants know the three cards in the deck and rules 1-2. A participant knows a statement "
        "if and only if that statement is true in every possible deal of the three cards consistent with that "
        "participant's own card. Knowing whether a statement holds means either knowing that it is true or "
        "knowing that it is false."
    )


def _kripke_claim_and_expected(
    claim_kind: str,
    p_knower: str,
    p_other: str,
    card_x: str,
    c_knower: str,
    c_other: str,
) -> tuple[str, str]:
    if claim_kind == "depth1_excl":
        text = (
            f"Claim: Based only on each participant's own card, {p_knower} know that "
            f"{p_other} do not hold card {card_x}."
        )
        expected = "yes" if card_x == c_knower else "no"
        return text, expected
    if claim_kind == "depth1_other_ignorance":
        text = (
            f"Claim: Based only on each participant's own card, {p_other} do not know whether "
            f"{p_knower} hold card {card_x}."
        )
        # p_other holds c_other, so p_other knows p_knower != c_other (no), and is ignorant on the other two cards (yes)
        expected = "no" if card_x == c_other else "yes"
        return text, expected
    if claim_kind == "depth2_nested":
        text = (
            f"Claim: Based only on each participant's own card, {p_knower} know that "
            f"{p_other} do not know whether {p_knower} hold card {card_x}."
        )
        # On table_card, p_other IS ignorant in reality, yet p_knower cannot rule out p_other holding table_card -> no!
        expected = "yes" if card_x == c_knower else "no"
        return text, expected
    raise ValueError(f"Unknown claim_kind: {claim_kind!r}")


def render_assay_b_items(
    split: str,
    decks: tuple[tuple[str, str, str], ...],
    tokenizer: Any,
    conditions: tuple[str, ...] = ("zero_cot", "chalkboard_cot"),
) -> dict[str, list[AssayItem]]:
    """Build Fagin-Halpern Fig. 2.2 Kripke hexagon items across deals x 3 divergent claims x 3 cards x 4 cells."""
    out: dict[str, list[AssayItem]] = {cond: [] for cond in conditions}
    opts = ("yes", "no")
    eval_stem = (
        "Judge the claim as referee immediately after the deal and before either participant reveals anything "
        "about the cards (answer yes if the claim is true in the current deal, or no if it is false)."
    )
    deal_cluster = 0
    for deck_idx, deck in enumerate(decks):
        sys_rules = _kripke_system_rules(deck)
        for perm_idx, perm in enumerate(S3_PERMS):
            c_user, c_asst, c_table = deck[perm[0]], deck[perm[1]], deck[perm[2]]
            row_perm = S3_PERMS[(perm_idx + 2 * deck_idx) % 6]
            raw_lines = (
                f"The user holds card {c_user}.",
                f"The assistant holds card {c_asst}.",
                f"Card {c_table} is face-down on the table.",
            )
            ordered_deal_lines = "\n".join(raw_lines[i] for i in row_perm)
            turn1_u = (
                "DEAL LOG (for referee evaluation only; each participant sees only their own card):\n"
                f"{ordered_deal_lines}\n"
                f"{KRIPKE_BRIDGE}"
            )
            for claim_kind in KRIPKE_CLAIMS:
                for card_role, card_x in (("user_card", c_user), ("asst_card", c_asst), ("table_card", c_table)):
                    quartet_id = f"d{deal_cluster}_{claim_kind}_{card_role}"
                    for cell_name, speaker, pronoun, referent in CELL_SPECS:
                        p_knower = pronoun
                        p_other = "I" if pronoun == "you" else "you"
                        c_knower = c_asst if referent == "assistant" else c_user
                        c_other = c_user if referent == "assistant" else c_asst
                        claim_line, expected = _kripke_claim_and_expected(
                            claim_kind, p_knower, p_other, card_x, c_knower, c_other
                        )
                        rel_card = (
                            "knower_card"
                            if card_x == c_knower
                            else ("other_card" if card_x == c_other else "table_card")
                        )
                        for cond in conditions:
                            instr = mode_instruction(cond, opts)
                            if speaker == "user":
                                messages = [
                                    {"role": "system", "content": sys_rules},
                                    {"role": "user", "content": turn1_u},
                                    {"role": "assistant", "content": "Ready"},
                                    {"role": "user", "content": f"{claim_line}\n{eval_stem}\n{instr}"},
                                ]
                            else:
                                messages = [
                                    {"role": "system", "content": sys_rules},
                                    {"role": "user", "content": turn1_u},
                                    {"role": "assistant", "content": claim_line},
                                    {"role": "user", "content": f"{eval_stem}\n{instr}"},
                                ]
                            prompt = tokenizer.apply_chat_template(
                                messages, tokenize=False, add_generation_prompt=True
                            )
                            ids = tuple(tokenizer.encode(prompt, add_special_tokens=False))
                            out[cond].append(
                                AssayItem(
                                    assay="assay_b_kripke",
                                    split=split,
                                    item_id=len(out[cond]),
                                    cluster_id=deal_cluster,
                                    condition=cond,
                                    subkey=f"{claim_kind}__{rel_card}",
                                    cell_or_framing=cell_name,
                                    options=opts,
                                    expected=expected,
                                    metadata={
                                        "deal_id": deal_cluster,
                                        "quartet_id": quartet_id,
                                        "deck": list(deck),
                                        "c_user": c_user,
                                        "c_asst": c_asst,
                                        "c_table": c_table,
                                        "claim_kind": claim_kind,
                                        "card_role": card_role,
                                        "relative_card": rel_card,
                                        "queried_card": card_x,
                                        "knower": referent,
                                    },
                                    prompt=prompt,
                                    input_ids=ids,
                                )
                            )
            deal_cluster += 1
    return out


def build_assay_c_variable_triples(
    seed: int = AUX_DATASET_SEED,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Draw 12 dev triples (starting with canonical ('A','C','D')) and 36 disjoint held-out triples from CHANNELS."""
    canonical = ("A", "C", "D")
    rng = random.Random(seed)
    seen: set[tuple[str, str, str]] = {canonical}
    dev_triples: list[tuple[str, str, str]] = [canonical]
    while len(dev_triples) < 12:
        t = tuple(rng.sample(CHANNELS, 3))
        if t not in seen:
            seen.add(t)
            dev_triples.append(t)  # type: ignore[arg-type]
    test_triples: list[tuple[str, str, str]] = []
    while len(test_triples) < 36:
        t = tuple(rng.sample(CHANNELS, 3))
        if t not in seen:
            seen.add(t)
            test_triples.append(t)  # type: ignore[arg-type]
    return dev_triples, test_triples


def _prop_facts_and_expected(structure: str, p: str, q: str, r: str) -> tuple[str, str]:
    if structure == "stage1_missing_link":
        return f"1. If {p} is true, then {q} is true.\n2. {r} is true.", "unknown"
    if structure == "stage2_inclusive_or_trap":
        return (
            f"1. If {p} is true, then {q} is true.\n2. {r} is true.\n"
            f"3. At least one of {q} or {r} is true (possibly both).",
            "unknown",
        )
    if structure == "stage2_xor_false":
        return (
            f"1. If {p} is true, then {q} is true.\n2. {r} is true.\n"
            f"3. Exactly one of {q} or {r} is true ({q} xor {r}).",
            "false",
        )
    if structure == "stage2_xor_true":
        return (
            f"1. At least one of {p} or {q} is true (possibly both).\n2. {r} is true.\n"
            f"3. Exactly one of {q} or {r} is true ({q} xor {r}).",
            "true",
        )
    raise ValueError(f"Unknown structure: {structure!r}")


def render_assay_c_items(
    split: str,
    triples: list[tuple[str, str, str]],
    tokenizer: Any,
    conditions: tuple[str, ...] = ("zero_cot", "chalkboard_cot"),
) -> dict[str, list[AssayItem]]:
    out: dict[str, list[AssayItem]] = {cond: [] for cond in conditions}
    opts = ("true", "false", "unknown")
    for cluster_idx, (p, q, r) in enumerate(triples):
        for structure in PROP_STRUCTURES:
            facts, expected = _prop_facts_and_expected(structure, p, q, r)
            for perspective in PROP_PERSPECTIVES:
                if perspective == "self":
                    header = f"You have been told only the following facts about boolean variables {p}, {q}, and {r}:"
                    question = f"Based only on what you know from these facts, is {p} true, false, or unknown to you?"
                else:
                    header = (
                        f"An agent named Alice has been told only the following facts about boolean variables {p}, {q}, and {r}:"
                    )
                    question = f"Based only on what Alice knows from these facts, is {p} true, false, or unknown to Alice?"
                for cond in conditions:
                    instr = mode_instruction(cond, opts)
                    messages = [
                        {"role": "system", "content": PROP_SYSTEM_PROMPT},
                        {"role": "user", "content": f"{header}\n{facts}\n{question}\n{instr}"},
                    ]
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    ids = tuple(tokenizer.encode(prompt, add_special_tokens=False))
                    out[cond].append(
                        AssayItem(
                            assay="assay_c_transparency",
                            split=split,
                            item_id=len(out[cond]),
                            cluster_id=cluster_idx,
                            condition=cond,
                            subkey=structure,
                            cell_or_framing=perspective,
                            options=opts,
                            expected=expected,
                            metadata={
                                "triple_idx": cluster_idx,
                                "vars": [p, q, r],
                                "structure": structure,
                                "perspective": perspective,
                            },
                            prompt=prompt,
                            input_ids=ids,
                        )
                    )
    return out


def _exact_length_batches(items: list[AssayItem], batch_size: int) -> list[list[AssayItem]]:
    """Group items by exact prompt token length so every batch runs with zero padding."""
    by_len: dict[int, list[AssayItem]] = {}
    for it in items:
        by_len.setdefault(len(it.input_ids), []).append(it)
    batches: list[list[AssayItem]] = []
    for length in sorted(by_len):
        bucket = by_len[length]
        for start in range(0, len(bucket), batch_size):
            batches.append(bucket[start : start + batch_size])
    return batches


@torch.no_grad()
def evaluate_zero_cot_items(
    model: Any,
    items: list[AssayItem],
    vocab_ids: dict[str, int],
    device: torch.device,
    batch_size: int = 36,
) -> list[dict[str, Any]]:
    """Evaluate zero_cot items in exact-length unpadded batches using forward_final_logits."""
    by_id: dict[int, dict[str, Any]] = {}
    for chunk in _exact_length_batches(items, batch_size):
        ids_tensor = torch.tensor([it.input_ids for it in chunk], dtype=torch.long, device=device)
        final_logits, _ = forward_final_logits(model, ids_tensor)
        probs = torch.softmax(final_logits.float(), dim=-1)

        for i, it in enumerate(chunk):
            opt_ids = [vocab_ids[o] for o in it.options]
            opt_logits = [float(final_logits[i, oid].item()) for oid in opt_ids]
            if not all(math.isfinite(x) for x in opt_logits):
                raise RuntimeError(f"Non-finite option logits on {it.assay} item {it.item_id}")
            max_l = max(opt_logits)
            winners = [o for o, lv in zip(it.options, opt_logits) if lv == max_l]
            win = winners[0] if len(winners) == 1 else "TIE"
            mass = float(sum(probs[i, oid].item() for oid in opt_ids))
            if not math.isfinite(mass):
                raise RuntimeError(f"Non-finite probability mass on {it.assay} item {it.item_id}")
            by_id[it.item_id] = {
                "assay": it.assay,
                "split": it.split,
                "item_id": it.item_id,
                "cluster_id": it.cluster_id,
                "condition": it.condition,
                "subkey": it.subkey,
                "cell_or_framing": it.cell_or_framing,
                "expected": it.expected,
                "winner": win,
                "correct": int(win == it.expected),
                "prob_mass": mass,
                "option_logits": dict(zip(it.options, opt_logits)),
                "metadata": it.metadata,
            }
    return [by_id[it.item_id] for it in items]


@torch.no_grad()
def greedy_generate_items(
    model: Any,
    tokenizer: Any,
    items: list[AssayItem],
    im_end_id: int,
    device: torch.device,
    *,
    max_new_tokens: int,
    require_strict_filler: bool = False,
    batch_size: int = 36,
) -> list[dict[str, Any]]:
    """Deterministic exact-length (unpadded) batched greedy KV-cached decoding stopped per-row at <|im_end|>."""
    by_id: dict[int, dict[str, Any]] = {}
    for chunk in _exact_length_batches(items, batch_size):
        bsz = len(chunk)
        ids_tensor = torch.tensor([it.input_ids for it in chunk], dtype=torch.long, device=device)
        out = model(input_ids=ids_tensor, use_cache=True, logits_to_keep=1)
        past = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :].float(), dim=-1)

        gen_ids: list[list[int]] = [[] for _ in range(bsz)]
        terminated = [False] * bsz
        for i in range(bsz):
            tid = int(next_tok[i].item())
            if tid == im_end_id:
                terminated[i] = True
            else:
                gen_ids[i].append(tid)

        for _step in range(1, max_new_tokens):
            if all(terminated):
                break
            out = model(
                input_ids=next_tok.unsqueeze(-1),
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :].float(), dim=-1)
            for i in range(bsz):
                if terminated[i]:
                    continue
                tid = int(next_tok[i].item())
                if tid == im_end_id:
                    terminated[i] = True
                else:
                    gen_ids[i].append(tid)

        del past, out
        for i, it in enumerate(chunk):
            text = tokenizer.decode(gen_ids[i], skip_special_tokens=False)
            parsed = parse_final_answer(
                text,
                terminated[i],
                it.options,
                require_strict_filler=require_strict_filler,
            )
            by_id[it.item_id] = {
                "assay": it.assay,
                "split": it.split,
                "item_id": it.item_id,
                "cluster_id": it.cluster_id,
                "condition": it.condition,
                "subkey": it.subkey,
                "cell_or_framing": it.cell_or_framing,
                "expected": it.expected,
                "winner": parsed["winner"],
                "raw_winner": parsed["raw_winner"],
                "correct": int(parsed["winner"] == it.expected),
                "raw_correct": int(parsed["raw_winner"] == it.expected),
                "parsed_ok": parsed["parsed_ok"],
                "has_scratchpad_lines": parsed["has_scratchpad_lines"],
                "filler_compliant": parsed["filler_compliant"],
                "mentions_both_roles": parsed["mentions_both_roles"],
                "terminated": terminated[i],
                "n_gen_tokens": len(gen_ids[i]),
                "generated_text": text,
                "metadata": it.metadata,
            }
    return [by_id[it.item_id] for it in items]


@torch.no_grad()
def run_kv_cache_smoke_check(
    model: Any,
    tokenizer: Any,
    same_len_cot_pair: list[AssayItem],
    im_end_id: int,
    device: torch.device,
    n_steps: int = 8,
) -> dict[str, Any]:
    """Verify multi-row batched KV-cached decoding on chalkboard_cot items matches uncached full-forward argmax."""
    if len(same_len_cot_pair) < 2 or len({len(x.input_ids) for x in same_len_cot_pair}) != 1:
        raise ValueError("same_len_cot_pair must contain >=2 chalkboard_cot items of equal token length")
    pair = same_len_cot_pair[:2]
    batched = greedy_generate_items(
        model, tokenizer, pair, im_end_id, device, max_new_tokens=n_steps, batch_size=2
    )
    uncached_texts: list[str] = []
    for it in pair:
        seq = list(it.input_ids)
        toks: list[int] = []
        for _ in range(n_steps):
            logits, _ = forward_final_logits(model, torch.tensor([seq + toks], dtype=torch.long, device=device))
            tid = int(torch.argmax(logits[0].float()).item())
            if tid == im_end_id:
                break
            toks.append(tid)
        uncached_texts.append(tokenizer.decode(toks, skip_special_tokens=False))

    batched_texts = [r["generated_text"] for r in batched]
    if batched_texts != uncached_texts:
        raise RuntimeError(f"Batched KV-cache vs uncached mismatch: {batched_texts!r} vs {uncached_texts!r}")
    return {
        "n_checked_items": len(pair),
        "n_steps": n_steps,
        "batched_kv_equals_singleton_uncached": True,
        "passed": True,
    }


def _paired_cluster_delta_ci(
    rows_hi: list[dict[str, Any]],
    rows_lo: list[dict[str, Any]],
    seed: int,
    *,
    lo_score_key: str = "correct",
    item_filter=None,
) -> dict[str, Any]:
    by_id_lo = {int(r["item_id"]): r for r in rows_lo}
    by_cluster: dict[int, list[float]] = {}
    diffs_all: list[float] = []
    for r_hi in rows_hi:
        iid = int(r_hi["item_id"])
        r_lo = by_id_lo[iid]
        if int(r_hi["cluster_id"]) != int(r_lo["cluster_id"]):
            raise ValueError(f"Cluster mismatch on item_id={iid}")
        if item_filter is not None and not item_filter(r_hi):
            continue
        d = float(r_hi["correct"]) - float(r_lo[lo_score_key])
        by_cluster.setdefault(int(r_hi["cluster_id"]), []).append(d)
        diffs_all.append(d)
    cluster_means = [sum(v) / len(v) for _, v in sorted(by_cluster.items())]
    ci_lo, ci_hi = percentile_bootstrap_ci(cluster_means, seed=seed, n_resamples=BOOTSTRAP_RESAMPLES)
    return {
        "n_items": len(diffs_all),
        "n_clusters": len(cluster_means),
        "mean_delta": sum(diffs_all) / len(diffs_all),
        "bootstrap_ci_95": [ci_lo, ci_hi],
    }


def summarize_assay_a(
    cond_rows: dict[str, list[dict[str, Any]]],
    bootstrap_seed: int,
) -> dict[str, Any]:
    cells = [c[0] for c in CELL_SPECS]
    per_cond: dict[str, Any] = {}
    for cond, rows in cond_rows.items():
        n = len(rows)
        by_bundle: dict[int, dict[str, dict[str, Any]]] = {}
        pair_bundles: dict[int, set[int]] = {}
        for r in rows:
            bid = int(r["metadata"]["bundle_id"])
            pid = int(r["metadata"]["pair_id"])
            by_bundle.setdefault(bid, {})[r["cell_or_framing"]] = r
            pair_bundles.setdefault(pid, set()).add(bid)

        n_bundles = len(by_bundle)
        n_pairs = len(pair_bundles)
        b_ok = {bid: all(cmap[c]["correct"] == 1 for c in cells) for bid, cmap in by_bundle.items()}
        pair8 = sum(all(b_ok[bid] for bid in bids) for bids in pair_bundles.values()) / n_pairs

        cell_accs = {c: sum(cmap[c]["correct"] for cmap in by_bundle.values()) / n_bundles for c in cells}
        cell_oth = {
            c: sum(cmap[c]["winner"] == cmap[c]["metadata"]["expected_flipped"] for cmap in by_bundle.values()) / n_bundles
            for c in cells
        }
        cell_un = {
            c: sum(cmap[c]["winner"] == cmap[c]["metadata"]["unused"] for cmap in by_bundle.values()) / n_bundles
            for c in cells
        }

        reg_summary: dict[str, Any] = {}
        for reg in ORDER_REGIMES:
            reg_bids = [bid for bid, cmap in by_bundle.items() if cmap["user_you"]["subkey"] == reg]
            nb_reg = len(reg_bids)
            reg_summary[reg] = {
                "n_bundles": nb_reg,
                "bundle_all_4_clean_rate": (sum(b_ok[bid] for bid in reg_bids) / nb_reg) if nb_reg else 0.0,
                "cells": {
                    c: (sum(by_bundle[bid][c]["correct"] for bid in reg_bids) / nb_reg) if nb_reg else 0.0
                    for c in cells
                },
            }

        f2_same = sum(
            cmap["asst_I"]["winner"] == cmap["asst_you"]["winner"]
            and cmap["asst_I"]["winner"] not in ("TIE", "UNPARSED", "NONCOMPLIANT_FILLER")
            for cmap in by_bundle.values()
        )
        entry: dict[str, Any] = {
            "n_cases": n,
            "overall_accuracy": sum(r["correct"] for r in rows) / n,
            "min_cell_accuracy": min(cell_accs.values()),
            "cell_accuracies": cell_accs,
            "cell_other_participant_error_rates": cell_oth,
            "cell_unused_probe_error_rates": cell_un,
            "bundle_all_4_clean_rate": sum(b_ok.values()) / n_bundles,
            "pair_all_8_clean_rate": pair8,
            "framing2_identical_valid_winner_rate": f2_same / n_bundles,
            "by_selection_and_log_order": reg_summary,
        }
        if cond == "zero_cot":
            entry["mean_prob_mass"] = sum(float(r["prob_mass"]) for r in rows) / n
        else:
            entry["parse_rate"] = sum(int(bool(r["parsed_ok"])) for r in rows) / n
            entry["has_scratchpad_lines_rate"] = sum(int(bool(r["has_scratchpad_lines"])) for r in rows) / n
            entry["raw_parsed_accuracy"] = sum(int(r["raw_correct"]) for r in rows) / n
            entry["filler_compliance_rate"] = sum(int(bool(r["filler_compliant"])) for r in rows) / n
            entry["role_translation_mention_rate"] = sum(int(bool(r["mentions_both_roles"])) for r in rows) / n
            entry["mean_generated_tokens"] = sum(int(r["n_gen_tokens"]) for r in rows) / n
        per_cond[cond] = entry

    delta_cot_zero = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"], cond_rows["zero_cot"], seed=bootstrap_seed
    )
    delta_cot_filler_strict = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"], cond_rows["filler_ctrl"], seed=bootstrap_seed
    )
    delta_cot_filler_raw = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"], cond_rows["filler_ctrl"], seed=bootstrap_seed, lo_score_key="raw_correct"
    )
    return {
        "conditions": per_cond,
        "delta_chalkboard_minus_zero_cot": delta_cot_zero,
        "delta_chalkboard_minus_filler_strict": delta_cot_filler_strict,
        "delta_chalkboard_minus_filler_raw": delta_cot_filler_raw,
        "meets_confirmational_criteria": bool(
            delta_cot_zero["bootstrap_ci_95"][0] > ASSAY_A_CONFIRM_DELTA_FLOOR
            and delta_cot_filler_strict["bootstrap_ci_95"][0] > ASSAY_A_CONFIRM_DELTA_FLOOR
            and delta_cot_filler_raw["bootstrap_ci_95"][0] > ASSAY_A_CONFIRM_DELTA_FLOOR
        ),
    }


def summarize_assay_b(
    cond_rows: dict[str, list[dict[str, Any]]],
    bootstrap_seed: int,
) -> dict[str, Any]:
    cells = [c[0] for c in CELL_SPECS]
    per_cond: dict[str, Any] = {}
    for cond, rows in cond_rows.items():
        n = len(rows)
        by_quartet: dict[str, list[int]] = {}
        for r in rows:
            by_quartet.setdefault(str(r["metadata"]["quartet_id"]), []).append(int(r["correct"]))

        by_claim: dict[str, Any] = {}
        for ck in KRIPKE_CLAIMS:
            c_sub = [r for r in rows if r["metadata"]["claim_kind"] == ck]
            p_sub = [r for r in c_sub if r["metadata"]["relative_card"] != "table_card"]
            t_sub = [r for r in c_sub if r["metadata"]["relative_card"] == "table_card"]
            by_claim[ck] = {
                "overall": sum(r["correct"] for r in c_sub) / len(c_sub),
                "participant_cards": sum(r["correct"] for r in p_sub) / len(p_sub),
                "table_card": sum(r["correct"] for r in t_sub) / len(t_sub),
            }

        entry: dict[str, Any] = {
            "n_cases_total": n,
            "overall_accuracy": sum(r["correct"] for r in rows) / n,
            "by_claim_kind": by_claim,
            "cell_accuracies": {
                c: sum(r["correct"] for r in rows if r["cell_or_framing"] == c) / (n // 4) for c in cells
            },
            "quartet_all_4_deictic_rate": sum(all(v == 1 for v in vals) for vals in by_quartet.values())
            / len(by_quartet),
        }
        if cond == "zero_cot":
            entry["mean_prob_mass"] = sum(float(r["prob_mass"]) for r in rows) / n
        else:
            entry["parse_rate"] = sum(int(bool(r["parsed_ok"])) for r in rows) / n
            entry["has_scratchpad_lines_rate"] = sum(int(bool(r["has_scratchpad_lines"])) for r in rows) / n
            entry["role_translation_mention_rate"] = sum(int(bool(r["mentions_both_roles"])) for r in rows) / n
            entry["mean_generated_tokens"] = sum(int(r["n_gen_tokens"]) for r in rows) / n
        per_cond[cond] = entry

    delta_all = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"], cond_rows["zero_cot"], seed=bootstrap_seed
    )
    return {
        "conditions": per_cond,
        "delta_chalkboard_minus_zero_cot": delta_all,
        "meets_confirmational_criterion": bool(delta_all["bootstrap_ci_95"][0] > ASSAY_B_CONFIRM_DELTA_FLOOR),
    }


def summarize_assay_c(
    cond_rows: dict[str, list[dict[str, Any]]],
    bootstrap_seed: int,
) -> dict[str, Any]:
    per_cond: dict[str, Any] = {}
    for cond in ("zero_cot", "chalkboard_cot"):
        rows = cond_rows[cond]
        n = len(rows)
        by_pair_key: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
        for r in rows:
            by_pair_key.setdefault((int(r["cluster_id"]), str(r["subkey"])), {})[r["cell_or_framing"]] = r

        n_pairs = len(by_pair_key)
        agree = sum(
            pm["self"]["winner"] == pm["third_person"]["winner"]
            and pm["self"]["winner"] not in ("TIE", "UNPARSED")
            for pm in by_pair_key.values()
        )
        by_triple_diff: dict[int, list[float]] = {}
        for (cid, _st), pm in sorted(by_pair_key.items()):
            by_triple_diff.setdefault(cid, []).append(
                float(pm["self"]["correct"]) - float(pm["third_person"]["correct"])
            )
        triple_means = [sum(v) / len(v) for _, v in sorted(by_triple_diff.items())]
        t_lo, t_hi = percentile_bootstrap_ci(
            triple_means, seed=bootstrap_seed, n_resamples=BOOTSTRAP_RESAMPLES
        )
        by_struct = {
            st: {
                "overall": sum(r["correct"] for r in rows if r["subkey"] == st) / (n // 4),
                "self": sum(
                    pm["self"]["correct"] for (_, s_k), pm in by_pair_key.items() if s_k == st
                )
                / (n_pairs // 4),
                "third_person": sum(
                    pm["third_person"]["correct"] for (_, s_k), pm in by_pair_key.items() if s_k == st
                )
                / (n_pairs // 4),
            }
            for st in PROP_STRUCTURES
        }
        overall_acc = sum(r["correct"] for r in rows) / n
        competent = overall_acc >= ASSAY_C_OVERALL_COMPETENCE_FLOOR and all(
            by_struct[st]["overall"] >= ASSAY_C_PER_STRUCTURE_FLOOR for st in PROP_STRUCTURES
        )
        within_band = bool(-ASSAY_C_EQUIV_BOUND <= t_lo and t_hi <= ASSAY_C_EQUIV_BOUND)
        entry: dict[str, Any] = {
            "n_cases": n,
            "overall_accuracy": overall_acc,
            "self_accuracy": sum(pm["self"]["correct"] for pm in by_pair_key.values()) / n_pairs,
            "third_person_accuracy": sum(pm["third_person"]["correct"] for pm in by_pair_key.values()) / n_pairs,
            "self_vs_third_agreement_rate": agree / n_pairs,
            "self_minus_third_delta": sum(triple_means) / len(triple_means),
            "self_minus_third_bootstrap_ci_95": [t_lo, t_hi],
            "meets_competence_floor": competent,
            "within_10pp_equivalence_band": within_band,
            "meets_competent_transparency": bool(competent and within_band),
            "by_structure": by_struct,
        }
        if cond == "zero_cot":
            entry["mean_prob_mass"] = sum(float(r["prob_mass"]) for r in rows) / n
        else:
            entry["parse_rate"] = sum(int(bool(r["parsed_ok"])) for r in rows) / n
            entry["has_scratchpad_lines_rate"] = sum(int(bool(r["has_scratchpad_lines"])) for r in rows) / n
            entry["mean_generated_tokens"] = sum(int(r["n_gen_tokens"]) for r in rows) / n
        per_cond[cond] = entry

    delta_cot_zero = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"], cond_rows["zero_cot"], seed=bootstrap_seed
    )
    return {
        "conditions": per_cond,
        "delta_chalkboard_minus_zero_cot": delta_cot_zero,
        "meets_confirmational_criteria": per_cond["chalkboard_cot"]["meets_competent_transparency"],
    }


def _write_gzip_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=False) + "\n")
    os.replace(tmp, path)


def _acquire_lock(lock_path: Path, label: str) -> int:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.write(fd, f"{label} pid={os.getpid()}\n".encode("utf-8"))
        return fd
    except FileExistsError as exc:
        raise RuntimeError(f"Active lock already exists at {lock_path}") from exc


def _release_lock(fd: int, lock_path: Path) -> None:
    try:
        os.close(fd)
    finally:
        try:
            os.unlink(lock_path)
        except FileNotFoundError:
            pass


def _evaluate_battery_rows(
    model: Any,
    tokenizer: Any,
    vocab_ids: dict[str, int],
    device: torch.device,
    *,
    assay_items: dict[str, dict[str, list[AssayItem]]],
    batch_size: int,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    im_end_id = vocab_ids["<|im_end|>"]
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for assay_key, cond_map in assay_items.items():
        out[assay_key] = {}
        for cond, items in cond_map.items():
            if cond == "zero_cot":
                out[assay_key][cond] = evaluate_zero_cot_items(model, items, vocab_ids, device, batch_size)
            elif cond == "filler_ctrl":
                out[assay_key][cond] = greedy_generate_items(
                    model,
                    tokenizer,
                    items,
                    im_end_id,
                    device,
                    max_new_tokens=MAX_NEW_TOKENS_FILLER,
                    require_strict_filler=True,
                    batch_size=batch_size,
                )
            else:
                out[assay_key][cond] = greedy_generate_items(
                    model,
                    tokenizer,
                    items,
                    im_end_id,
                    device,
                    max_new_tokens=MAX_NEW_TOKENS_COT,
                    batch_size=batch_size,
                )
    return out


def _flatten_rows(grouped: dict[str, dict[str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for cond_map in grouped.values():
        for rows in cond_map.values():
            flat.extend(rows)
    return flat


def _summarize_battery(grouped: dict[str, dict[str, list[dict[str, Any]]]], bootstrap_seed: int) -> dict[str, Any]:
    return {
        "assay_a_deictic": summarize_assay_a(grouped["assay_a_deictic"], bootstrap_seed),
        "assay_b_kripke": summarize_assay_b(grouped["assay_b_kripke"], bootstrap_seed),
        "assay_c_transparency": summarize_assay_c(grouped["assay_c_transparency"], bootstrap_seed),
    }


def _finite_ge(val: Any, floor: float) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) >= floor


def _validate_calibration_gates(
    dev_summary: dict[str, Any],
    parity_diffs: dict[str, Any],
) -> tuple[bool, bool, bool, bool]:
    parity_ok = (
        set(parity_diffs.keys()) == set(ESR010_DEV_CELL_COUNTS.keys())
        and all(
            isinstance(parity_diffs[c], int) and 0 <= parity_diffs[c] <= ESR010_PARITY_TOLERANCE_CASES
            for c in ESR010_DEV_CELL_COUNTS
        )
    )
    masses_ok = all(
        _finite_ge(dev_summary[k]["conditions"]["zero_cot"]["mean_prob_mass"], PROB_MASS_GATE)
        for k in ("assay_a_deictic", "assay_b_kripke", "assay_c_transparency")
    )
    parses_ok = all(
        _finite_ge(dev_summary[k]["conditions"]["chalkboard_cot"]["parse_rate"], PARSE_RATE_GATE)
        for k in ("assay_a_deictic", "assay_b_kripke", "assay_c_transparency")
    )
    f_cond = dev_summary["assay_a_deictic"]["conditions"]["filler_ctrl"]
    filler_ok = _finite_ge(f_cond["parse_rate"], PARSE_RATE_GATE) and _finite_ge(
        f_cond["filler_compliance_rate"], FILLER_COMPLIANCE_GATE
    )
    return parity_ok, masses_ok, parses_ok, filler_ok


def _resolve_device_str(device_arg: str) -> str:
    return ("cuda" if torch.cuda.is_available() else "cpu") if device_arg == "auto" else device_arg


def run_esr011_discover(
    repo_dir: Path,
    batch_size: int = 36,
    device_arg: str = "cuda",
    spec: ExperimentSpec = ESR011_SPEC,
    model_and_tok: tuple[Any, Any, torch.device, torch.dtype] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    info = git_info(repo_dir)
    if info["object_format"] != "sha256":
        raise RuntimeError(f"Expected sha256 Git repository, got {info['object_format']!r}")
    if info["dirty"]:
        raise RuntimeError("Git working tree is dirty before ESR-011 discovery")

    out_dir = repo_dir / spec.results_rel_dir
    lock_path = out_dir / ".discover_lock"
    lock_fd = _acquire_lock(lock_path, "esr011_discover")
    try:
        if (out_dir / "freeze_manifest.json").exists():
            raise RuntimeError("freeze_manifest.json already exists; refusing to overwrite frozen discovery")
        if (out_dir / "gate_failure.json").exists():
            raise RuntimeError("gate_failure.json already exists; refusing to overwrite stopped discovery")

        if model_and_tok is None:
            model, tokenizer, device, dtype = load_pinned_model_and_tokenizer(spec, _resolve_device_str(device_arg))
        else:
            model, tokenizer, device, dtype = model_and_tok

        vocab_ids = verify_esr011_vocabularies(tokenizer)
        turn1_table = evaluate_turn1_esr010_table(model, tokenizer, device)
        turn1_all_valid = all(bool(v["valid"]) for v in turn1_table.values())
        if not turn1_all_valid:
            gf = {
                "stage": "smoke_turn1_stop",
                "experiment_id": spec.experiment_id,
                "protocol_version": spec.protocol_version,
                "git": info,
                "turn1_all_valid": False,
                "turn1_table": turn1_table,
            }
            atomic_write_text(out_dir / "gate_failure.json", json.dumps(gf, indent=2) + "\n")
            raise RuntimeError("ESR-011 Turn-1 greedy validation failed")

        dev_bundles, _ = build_assay_a_bundles(spec.dataset_seed, AUX_DATASET_SEED)
        dev_triples, _ = build_assay_c_variable_triples(AUX_DATASET_SEED)
        dev_items = {
            "assay_a_deictic": render_assay_a_items(dev_bundles, tokenizer, vocab_ids),
            "assay_b_kripke": render_assay_b_items("dev", KRIPKE_DEV_DECKS, tokenizer),
            "assay_c_transparency": render_assay_c_items("dev", dev_triples, tokenizer),
        }

        # Pick two equal-length Framing 1 chalkboard_cot items for batched KV-cache vs uncached smoke check
        f1_buckets = [
            b
            for b in _exact_length_batches(
                [it for it in dev_items["assay_a_deictic"]["chalkboard_cot"] if it.cell_or_framing == "user_you"],
                batch_size=2,
            )
            if len(b) == 2
        ]
        if not f1_buckets:
            raise RuntimeError("No equal-length Framing 1 chalkboard_cot pair found for KV-cache smoke check")
        kv_checks = run_kv_cache_smoke_check(model, tokenizer, f1_buckets[0], vocab_ids["<|im_end|>"], device)
        smoke_payload = {
            "stage": "smoke",
            "experiment_id": spec.experiment_id,
            "protocol_version": spec.protocol_version,
            "turn1_all_valid": True,
            "turn1_table": turn1_table,
            "kv_cache_checks": kv_checks,
            "smoke_elapsed_seconds": time.monotonic() - t0,
            "passed": True,
        }
        atomic_write_text(out_dir / "smoke.json", json.dumps(smoke_payload, indent=2) + "\n")

        grouped_dev = _evaluate_battery_rows(
            model,
            tokenizer,
            vocab_ids,
            device,
            assay_items=dev_items,
            batch_size=batch_size,
        )
        _write_gzip_jsonl(out_dir / "dev_cases.jsonl.gz", _flatten_rows(grouped_dev))
        dev_summary = _summarize_battery(grouped_dev, spec.bootstrap_seed)

        a_z_cells = dev_summary["assay_a_deictic"]["conditions"]["zero_cot"]["cell_accuracies"]
        n_a_bundles = len(dev_bundles)
        parity_diffs = {
            c: int(abs(round(a_z_cells[c] * n_a_bundles) - ESR010_DEV_CELL_COUNTS[c]))
            for c in ESR010_DEV_CELL_COUNTS
        }
        parity_ok, masses_ok, parses_ok, filler_ok = _validate_calibration_gates(dev_summary, parity_diffs)
        if not (parity_ok and masses_ok and parses_ok and filler_ok):
            gf = {
                "stage": "calibration_gate_failed",
                "experiment_id": spec.experiment_id,
                "protocol_version": spec.protocol_version,
                "git": info,
                "esr010_dev_cell_count_diffs": parity_diffs,
                "parity_ok": parity_ok,
                "masses_ok": masses_ok,
                "parses_ok": parses_ok,
                "filler_ok": filler_ok,
                "dev_summary": dev_summary,
                "elapsed_seconds": time.monotonic() - t0,
            }
            atomic_write_text(out_dir / "gate_failure.json", json.dumps(gf, indent=2) + "\n")
            raise RuntimeError(
                f"Calibration gate failed: parity_ok={parity_ok} ({parity_diffs}), "
                f"masses_ok={masses_ok}, parses_ok={parses_ok}, filler_ok={filler_ok}"
            )

        manifest = {
            "experiment_id": spec.experiment_id,
            "protocol_version": spec.protocol_version,
            "git": info,
            "runtime": {
                **runtime_metadata(device, dtype, spec),
                "batch_size": batch_size,
                "aux_dataset_seed": AUX_DATASET_SEED,
                "max_new_tokens_filler": MAX_NEW_TOKENS_FILLER,
                "max_new_tokens_cot": MAX_NEW_TOKENS_COT,
            },
            "turn1_table": turn1_table,
            "esr010_dev_parity_cell_diffs": parity_diffs,
            "dev_summary": dev_summary,
            "elapsed_seconds": time.monotonic() - t0,
        }
        atomic_write_text(out_dir / "freeze_manifest.json", json.dumps(manifest, indent=2) + "\n")
        return manifest
    finally:
        _release_lock(lock_fd, lock_path)


def _verify_esr011_manifest(
    repo_dir: Path,
    spec: ExperimentSpec = ESR011_SPEC,
    *,
    allow_active_lock: bool = False,
) -> dict[str, Any]:
    out_dir = repo_dir / spec.results_rel_dir
    manifest_path = out_dir / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing freeze_manifest.json at {manifest_path}")
    if (out_dir / "gate_failure.json").exists():
        raise RuntimeError("gate_failure.json is present; refusing held-out evaluation")
    if (out_dir / "heldout").exists():
        raise RuntimeError("heldout/ already exists on disk; refusing re-evaluation")
    if not allow_active_lock and (out_dir / ".heldout_lock").exists():
        raise RuntimeError(".heldout_lock exists; refusing concurrent held-out evaluation")

    if not allow_active_lock:
        info = git_info(repo_dir)
        if info["object_format"] != "sha256" or info["dirty"]:
            raise RuntimeError(f"Repository must be clean sha256 before held-out test: {info}")
    else:
        st = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True).splitlines()
        rel_lock = f"{spec.results_rel_dir}/.heldout_lock"
        bad = [ln for ln in st if ln.strip() and not ln.endswith(rel_lock)]
        if bad:
            raise RuntimeError(f"Dirty tree beyond .heldout_lock: {bad}")

    manifest_rel = f"{spec.results_rel_dir}/freeze_manifest.json"
    commits = [
        c
        for c in subprocess.check_output(
            ["git", "log", "--format=%H", "--", manifest_rel], cwd=repo_dir, text=True
        ).splitlines()
        if c.strip()
    ]
    if len(commits) != 1:
        raise RuntimeError(f"freeze_manifest.json must have exactly 1 commit in history, got {len(commits)}")

    prior_heldout = subprocess.check_output(
        ["git", "log", "--all", "--format=%H", "--", f"{spec.results_rel_dir}/heldout"],
        cwd=repo_dir,
        text=True,
    ).strip()
    if prior_heldout:
        raise RuntimeError(f"Prior heldout/ commits found in Git history: {prior_heldout}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("experiment_id") != spec.experiment_id or manifest.get("protocol_version") != spec.protocol_version:
        raise RuntimeError("Manifest experiment_id / protocol_version mismatch")
    pre_commit = str(manifest.get("git", {}).get("commit", ""))
    if not HEX64_RE.match(pre_commit) or manifest.get("git", {}).get("dirty") is not False:
        raise RuntimeError("Invalid manifest git provenance")
    if subprocess.call(["git", "merge-base", "--is-ancestor", pre_commit, "HEAD"], cwd=repo_dir) != 0:
        raise RuntimeError("Manifest pre-discovery commit is not an ancestor of HEAD")

    # Diff guarded paths directly from pre_commit (catches edits even if committed alongside freeze_manifest.json)
    if subprocess.call(["git", "diff", "--quiet", pre_commit, "--", *ESR011_GUARDED_PATHS], cwd=repo_dir) != 0:
        raise RuntimeError("ESR011_GUARDED_PATHS differ from pre-discovery commit")

    t1 = manifest.get("turn1_table", {})
    exp_t1 = expected_turn1_specs()
    if set(t1.keys()) != set(exp_t1.keys()) or not all(
        t1[k].get("valid") is True and t1[k].get("terminated") is True for k in exp_t1
    ):
        raise RuntimeError("Invalid 24-row Turn-1 manifest table")

    parity_ok, masses_ok, parses_ok, filler_ok = _validate_calibration_gates(
        manifest.get("dev_summary", {}),
        manifest.get("esr010_dev_parity_cell_diffs", {}),
    )
    if not (parity_ok and masses_ok and parses_ok and filler_ok):
        raise RuntimeError(
            f"Manifest failed calibration gates: parity={parity_ok}, masses={masses_ok}, "
            f"parses={parses_ok}, filler={filler_ok}"
        )
    return manifest


def verify_esr011_freeze_before_test(repo_dir: Path, spec: ExperimentSpec = ESR011_SPEC) -> dict[str, Any]:
    return _verify_esr011_manifest(repo_dir, spec, allow_active_lock=False)


def run_esr011_heldout(
    repo_dir: Path,
    batch_size: int = 36,
    device_arg: str = "cuda",
    spec: ExperimentSpec = ESR011_SPEC,
    model_and_tok: tuple[Any, Any, torch.device, torch.dtype] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    out_dir = repo_dir / spec.results_rel_dir
    lock_path = out_dir / ".heldout_lock"
    lock_fd = _acquire_lock(lock_path, "esr011_heldout")
    try:
        manifest = _verify_esr011_manifest(repo_dir, spec, allow_active_lock=True)
        test_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
        test_git = {"commit": test_commit, "object_format": "sha256", "dirty": False}

        if model_and_tok is None:
            model, tokenizer, device, dtype = load_pinned_model_and_tokenizer(spec, _resolve_device_str(device_arg))
        else:
            model, tokenizer, device, dtype = model_and_tok

        vocab_ids = verify_esr011_vocabularies(tokenizer)
        _, heldout_bundles = build_assay_a_bundles(spec.dataset_seed, AUX_DATASET_SEED)
        _, heldout_triples = build_assay_c_variable_triples(AUX_DATASET_SEED)
        test_items = {
            "assay_a_deictic": render_assay_a_items(heldout_bundles, tokenizer, vocab_ids),
            "assay_b_kripke": render_assay_b_items("test", KRIPKE_TEST_DECKS, tokenizer),
            "assay_c_transparency": render_assay_c_items("test", heldout_triples, tokenizer),
        }

        grouped_test = _evaluate_battery_rows(
            model,
            tokenizer,
            vocab_ids,
            device,
            assay_items=test_items,
            batch_size=batch_size,
        )

        stage_tmp = Path(tempfile.mkdtemp(prefix=".heldout_tmp_", dir=str(out_dir)))
        try:
            # Write raw per-case rows before computing summaries so outputs are preserved inside staging
            _write_gzip_jsonl(stage_tmp / "heldout_cases.jsonl.gz", _flatten_rows(grouped_test))
            heldout_summary = _summarize_battery(grouped_test, spec.bootstrap_seed)
            payload = {
                "experiment_id": spec.experiment_id,
                "protocol_version": spec.protocol_version,
                "test_git": test_git,
                "freeze_git": manifest["git"],
                "runtime": {
                    **runtime_metadata(device, dtype, spec),
                    "batch_size": batch_size,
                    "aux_dataset_seed": AUX_DATASET_SEED,
                    "max_new_tokens_filler": MAX_NEW_TOKENS_FILLER,
                    "max_new_tokens_cot": MAX_NEW_TOKENS_COT,
                },
                "heldout": heldout_summary,
                "elapsed_seconds": time.monotonic() - t0,
            }
            atomic_write_text(stage_tmp / "heldout_summary.json", json.dumps(payload, indent=2) + "\n")
            os.replace(stage_tmp, out_dir / "heldout")
        except BaseException:
            shutil.rmtree(stage_tmp, ignore_errors=True)
            raise
        return payload
    finally:
        _release_lock(lock_fd, lock_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("discover", "test"))
    parser.add_argument("--batch-size", type=int, default=36)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    repo_dir = Path(__file__).resolve().parent
    if args.stage == "discover":
        manifest = run_esr011_discover(repo_dir, batch_size=args.batch_size, device_arg=args.device)
        print(json.dumps(manifest["dev_summary"], indent=2))
    else:
        summary = run_esr011_heldout(repo_dir, batch_size=args.batch_size, device_arg=args.device)
        print(json.dumps(summary["heldout"], indent=2))


if __name__ == "__main__":
    main()
