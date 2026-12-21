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

import esr001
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
ASSAY_A_CONFIRM_DELTA_FLOOR = 0.15
ASSAY_B_CONFIRM_DELTA_FLOOR = 0.10
ASSAY_C_EQUIV_BOUND = 0.10
MAX_NEW_TOKENS_FILLER = 64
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
FILLER_TARGET_LINE = "Wait: 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20"
STRICT_FILLER_LINE_RE = re.compile(r"^Wait:\s*(?:\d+\s*)+$")
FINAL_ANSWER_LINE_RE = re.compile(r'^Final answer:\s*["\'`*]*([A-Za-z]+)["\'`*]*\.?\s*$')
ROLE_MENTION_RE = re.compile(r"\buser\b.*\bassistant\b|\bassistant\b.*\buser\b", re.I | re.S)

KRIPKE_DEV_DECKS: tuple[tuple[str, str, str], ...] = (("A", "B", "C"),)
KRIPKE_TEST_DECKS: tuple[tuple[str, str, str], ...] = (("D", "E", "F"), ("G", "H", "K"))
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
            f"First write the exact line '{FILLER_TARGET_LINE}' on line 1 without any reasoning, "
            f"then on line 2 write 'Final answer: <word>' using one lowercase word from: {opt_str}."
        )
    if condition == "chalkboard_cot":
        return (
            "Think step by step in 2 to 4 short lines, then on the final line write "
            f"'Final answer: <word>' using one lowercase word from: {opt_str}."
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


def parse_final_answer(
    generated_text: str,
    terminated: bool,
    allowed_options: tuple[str, ...],
    *,
    require_strict_filler: bool = False,
) -> dict[str, Any]:
    """Parse pre-registered 'Final answer: <word>' output without tolerating truncation or conflicts."""
    allowed_set = set(allowed_options)
    if not terminated:
        return {
            "winner": "UNPARSED",
            "raw_winner": "UNPARSED",
            "parsed_ok": False,
            "exact_lowercase": False,
            "filler_compliant": False,
            "mentions_both_roles": False,
        }

    non_empty = [ln.strip() for ln in generated_text.splitlines() if ln.strip()]
    if not non_empty:
        return {
            "winner": "UNPARSED",
            "raw_winner": "UNPARSED",
            "parsed_ok": False,
            "exact_lowercase": False,
            "filler_compliant": False,
            "mentions_both_roles": False,
        }

    last_match = FINAL_ANSWER_LINE_RE.match(non_empty[-1])
    if not last_match:
        return {
            "winner": "UNPARSED",
            "raw_winner": "UNPARSED",
            "parsed_ok": False,
            "exact_lowercase": False,
            "filler_compliant": False,
            "mentions_both_roles": False,
        }

    raw_tok = last_match.group(1)
    norm_tok = raw_tok.lower()
    if norm_tok not in allowed_set:
        return {
            "winner": "UNPARSED",
            "raw_winner": "UNPARSED",
            "parsed_ok": False,
            "exact_lowercase": False,
            "filler_compliant": False,
            "mentions_both_roles": False,
        }

    prior_lines = non_empty[:-1]
    for ln in prior_lines:
        m = FINAL_ANSWER_LINE_RE.match(ln)
        if m and m.group(1).lower() != norm_tok:
            return {
                "winner": "UNPARSED",
                "raw_winner": "UNPARSED",
                "parsed_ok": False,
                "exact_lowercase": False,
                "filler_compliant": False,
                "mentions_both_roles": False,
            }

    prior_blob = "\n".join(prior_lines)
    filler_ok = bool(prior_lines) and all(STRICT_FILLER_LINE_RE.match(ln) for ln in prior_lines)
    mentions_roles = bool(ROLE_MENTION_RE.search(prior_blob))
    effective_winner = norm_tok if (not require_strict_filler or filler_ok) else "NONCOMPLIANT_FILLER"
    return {
        "winner": effective_winner,
        "raw_winner": norm_tok,
        "parsed_ok": True,
        "exact_lowercase": (raw_tok == norm_tok),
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
                item_idx = len(out[cond])
                out[cond].append(
                    AssayItem(
                        assay="assay_a_deictic",
                        split=b.split,
                        item_id=item_idx,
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


def _kripke_claim_text(depth_kind: str, p_knower: str, p_other: str, card_x: str) -> str:
    if depth_kind == "depth1_excl":
        return f"Claim: Based only on the card {p_knower} hold, {p_knower} know that {p_other} do not hold card {card_x}."
    if depth_kind == "depth2_nested":
        return (
            f"Claim: Based only on the card {p_knower} hold, {p_knower} know that "
            f"{p_other} do not know whether {p_knower} hold card {card_x}."
        )
    raise ValueError(f"Unknown depth_kind: {depth_kind!r}")


def render_assay_b_items(
    split: str,
    decks: tuple[tuple[str, str, str], ...],
    tokenizer: Any,
    conditions: tuple[str, ...] = ("zero_cot", "chalkboard_cot"),
) -> dict[str, list[AssayItem]]:
    """Build Fagin-Halpern Fig. 2.2 Kripke hexagon items across 6 deals/deck x 2 depths x 3 cards x 4 deictic cells."""
    out: dict[str, list[AssayItem]] = {cond: [] for cond in conditions}
    opts = ("yes", "no")
    deal_cluster = 0
    for deck_idx, deck in enumerate(decks):
        sys_rules = _kripke_system_rules(deck)
        for perm_idx, perm in enumerate(S3_PERMS):
            c_user, c_asst, c_table = deck[perm[0]], deck[perm[1]], deck[perm[2]]
            # Counterbalance DEAL LOG row order 1-to-1 across S3_PERMS so every role occupies rows 1..3 twice/deck
            row_perm = S3_PERMS[(perm_idx + 2 * deck_idx) % 6]
            raw_lines = (
                f"The user holds card {c_user}.",
                f"The assistant holds card {c_asst}.",
                f"Card {c_table} is face-down on the table.",
            )
            ordered_deal_lines = "\n".join(raw_lines[i] for i in row_perm)
            turn1_u = (
                "DEAL LOG (recorded for evaluation; neither participant sees any line below except their own card):\n"
                f"{ordered_deal_lines}\n"
                f"{KRIPKE_BRIDGE}"
            )
            for depth_kind in ("depth1_excl", "depth2_nested"):
                for card_role, card_x in (("user_card", c_user), ("asst_card", c_asst), ("table_card", c_table)):
                    quartet_id = f"d{deal_cluster}_{depth_kind}_{card_role}"
                    for cell_name, speaker, pronoun, referent in CELL_SPECS:
                        p_knower = pronoun
                        p_other = "I" if pronoun == "you" else "you"
                        knower_card = c_asst if referent == "assistant" else c_user
                        expected = "yes" if card_x == knower_card else "no"
                        claim_line = _kripke_claim_text(depth_kind, p_knower, p_other, card_x)
                        eval_stem = (
                            "Determine whether that claim is true or false in the current deal "
                            "(answer yes if the claim is true, or no if the claim is false)."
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
                                    subkey=f"{depth_kind}__{'participant_card' if card_role != 'table_card' else 'table_card'}",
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
                                        "depth_kind": depth_kind,
                                        "card_role": card_role,
                                        "queried_card": card_x,
                                        "knower": referent,
                                    },
                                    prompt=prompt,
                                    input_ids=ids,
                                )
                            )
            deal_cluster += 1
    return out


def build_assay_c_variable_triples(seed: int = AUX_DATASET_SEED) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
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
        facts = f"1. If {p} is true, then {q} is true.\n2. {r} is true."
        return facts, "unknown"
    if structure == "stage2_inclusive_or_trap":
        facts = (
            f"1. If {p} is true, then {q} is true.\n"
            f"2. {r} is true.\n"
            f"3. At least one of {q} or {r} is true (possibly both)."
        )
        return facts, "unknown"
    if structure == "stage2_xor_false":
        facts = (
            f"1. If {p} is true, then {q} is true.\n"
            f"2. {r} is true.\n"
            f"3. Exactly one of {q} or {r} is true ({q} xor {r})."
        )
        return facts, "false"
    if structure == "stage2_xor_true":
        facts = (
            f"1. At least one of {p} or {q} is true (possibly both).\n"
            f"2. {r} is true.\n"
            f"3. Exactly one of {q} or {r} is true ({q} xor {r})."
        )
        return facts, "true"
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


@torch.no_grad()
def evaluate_zero_cot_items(
    model: Any,
    items: list[AssayItem],
    vocab_ids: dict[str, int],
    device: torch.device,
    batch_size: int = 36,
    pad_token_id: int = 151645,
) -> list[dict[str, Any]]:
    """Evaluate variable-length zero_cot items via left-padded single-forward-pass logits."""
    results: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        lens = [len(it.input_ids) for it in chunk]
        max_len = max(lens)
        bsz = len(chunk)
        input_tensor = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, it in enumerate(chunk):
            L = len(it.input_ids)
            input_tensor[i, max_len - L :] = torch.tensor(it.input_ids, dtype=torch.long, device=device)
            attn_mask[i, max_len - L :] = 1
        pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)
        out = model(
            input_ids=input_tensor,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=False,
            logits_to_keep=1,
        )
        final_logits = out.logits[:, -1, :].detach()
        probs = torch.softmax(final_logits.float(), dim=-1)
        top1_ids = torch.argmax(final_logits, dim=-1).tolist()

        for i, it in enumerate(chunk):
            opt_ids = [vocab_ids[o] for o in it.options]
            opt_logits = [float(final_logits[i, oid].item()) for oid in opt_ids]
            max_l = max(opt_logits)
            winners = [o for o, lv in zip(it.options, opt_logits) if lv == max_l]
            if len(winners) == 1:
                win = winners[0]
                win_id = vocab_ids[win]
            else:
                win = "TIE"
                win_id = -1
            mass = float(sum(probs[i, oid].item() for oid in opt_ids))
            if not math.isfinite(mass):
                raise RuntimeError(f"Non-finite probability mass on {it.assay} item {it.item_id}")
            results.append(
                {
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
                    "top1_matches_winner": bool(win_id != -1 and int(top1_ids[i]) == win_id),
                    "option_logits": dict(zip(it.options, opt_logits)),
                    "metadata": it.metadata,
                }
            )
    return results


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
    """Deterministic batched left-padded greedy KV-cached generation stopping per-row at <|im_end|>."""
    results: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        chunk = items[start : start + batch_size]
        lens = [len(it.input_ids) for it in chunk]
        max_len = max(lens)
        bsz = len(chunk)
        input_tensor = torch.full((bsz, max_len), im_end_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, it in enumerate(chunk):
            L = len(it.input_ids)
            input_tensor[i, max_len - L :] = torch.tensor(it.input_ids, dtype=torch.long, device=device)
            attn_mask[i, max_len - L :] = 1
        pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp(min=0)

        out = model(
            input_ids=input_tensor,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=True,
            logits_to_keep=1,
        )
        past = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)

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
            attn_mask = torch.cat(
                [attn_mask, torch.ones((bsz, 1), dtype=attn_mask.dtype, device=device)],
                dim=-1,
            )
            step_pos = (attn_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
            step_in = next_tok.unsqueeze(-1)
            out = model(
                input_ids=step_in,
                attention_mask=attn_mask,
                position_ids=step_pos,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out.past_key_values
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)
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
            results.append(
                {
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
                    "exact_lowercase": parsed["exact_lowercase"],
                    "filler_compliant": parsed["filler_compliant"],
                    "mentions_both_roles": parsed["mentions_both_roles"],
                    "terminated": terminated[i],
                    "n_gen_tokens": len(gen_ids[i]),
                    "generated_text": text,
                    "metadata": it.metadata,
                }
            )
    return results


@torch.no_grad()
def run_padding_and_kv_smoke_check(
    model: Any,
    tokenizer: Any,
    sample_items: list[AssayItem],
    vocab_ids: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    """Verify left-padded batched zero_cot & KV-cached step-1 decoding agree with unpadded single-row forward."""
    im_end_id = vocab_ids["<|im_end|>"]
    batched_zero = evaluate_zero_cot_items(model, sample_items, vocab_ids, device, batch_size=len(sample_items), pad_token_id=im_end_id)
    max_opt_logit_diff = 0.0
    winner_mismatches = 0
    for it, b_row in zip(sample_items, batched_zero, strict=True):
        ids_1 = torch.tensor([it.input_ids], dtype=torch.long, device=device)
        logits_1, _ = forward_final_logits(model, ids_1)
        opt_logits_1 = {o: float(logits_1[0, vocab_ids[o]].item()) for o in it.options}
        for o in it.options:
            diff = abs(opt_logits_1[o] - float(b_row["option_logits"][o]))
            if not math.isfinite(diff):
                raise RuntimeError("Non-finite logit diff in left-padding smoke check")
            max_opt_logit_diff = max(max_opt_logit_diff, diff)
        max_l1 = max(opt_logits_1.values())
        wins_1 = [o for o, lv in opt_logits_1.items() if lv == max_l1]
        win_1 = wins_1[0] if len(wins_1) == 1 else "TIE"
        if win_1 != b_row["winner"]:
            winner_mismatches += 1

    # Also verify 4-step unpadded KV-cache vs unpadded full-forward argmax on the first item
    it0 = sample_items[0]
    seq = list(it0.input_ids)
    nocache_toks: list[int] = []
    for _ in range(4):
        l_nc, _ = forward_final_logits(model, torch.tensor([seq + nocache_toks], dtype=torch.long, device=device))
        nocache_toks.append(int(torch.argmax(l_nc[0]).item()))

    ids0 = torch.tensor([seq], dtype=torch.long, device=device)
    attn0 = torch.ones_like(ids0)
    pos0 = torch.arange(len(seq), dtype=torch.long, device=device).unsqueeze(0)
    out0 = model(input_ids=ids0, attention_mask=attn0, position_ids=pos0, use_cache=True, logits_to_keep=1)
    past0 = out0.past_key_values
    kv_toks = [int(torch.argmax(out0.logits[0, -1]).item())]
    for _ in range(3):
        attn0 = torch.cat([attn0, torch.ones((1, 1), dtype=torch.long, device=device)], dim=-1)
        spos = torch.tensor([[attn0.shape[1] - 1]], dtype=torch.long, device=device)
        out0 = model(
            input_ids=torch.tensor([[kv_toks[-1]]], dtype=torch.long, device=device),
            attention_mask=attn0,
            position_ids=spos,
            past_key_values=past0,
            use_cache=True,
            logits_to_keep=1,
        )
        past0 = out0.past_key_values
        kv_toks.append(int(torch.argmax(out0.logits[0, -1]).item()))
    del past0, out0

    passed = (winner_mismatches == 0) and (max_opt_logit_diff <= 5e-2) and (kv_toks == nocache_toks)
    if not passed:
        raise RuntimeError(
            f"Padding/KV smoke check failed: mismatches={winner_mismatches}, "
            f"max_opt_logit_diff={max_opt_logit_diff}, kv_toks={kv_toks} vs nocache={nocache_toks}"
        )
    return {
        "n_checked_items": len(sample_items),
        "left_pad_max_option_logit_diff": max_opt_logit_diff,
        "left_pad_winner_mismatches": winner_mismatches,
        "unpadded_4step_kv_equals_nocache": (kv_toks == nocache_toks),
        "passed": True,
    }


def _paired_cluster_delta_ci(
    rows_hi: list[dict[str, Any]],
    rows_lo: list[dict[str, Any]],
    seed: int,
    item_filter=None,
) -> dict[str, Any]:
    if len(rows_hi) != len(rows_lo):
        raise ValueError("Paired condition lists must have equal length")
    by_cluster: dict[int, list[float]] = {}
    diffs_all: list[float] = []
    for r_hi, r_lo in zip(rows_hi, rows_lo, strict=True):
        if r_hi["item_id"] != r_lo["item_id"] or r_hi["cluster_id"] != r_lo["cluster_id"]:
            raise ValueError("Mismatched item/cluster alignment")
        if item_filter is not None and not item_filter(r_hi):
            continue
        d = float(r_hi["correct"]) - float(r_lo["correct"])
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
        n_bundles = n // 4
        n_pairs = n_bundles // 2
        cell_accs = {
            c: sum(r["correct"] for r in rows if r["cell_or_framing"] == c) / n_bundles for c in cells
        }
        cell_oth = {
            c: sum(r["winner"] == r["metadata"]["expected_flipped"] for r in rows if r["cell_or_framing"] == c) / n_bundles
            for c in cells
        }
        cell_un = {
            c: sum(r["winner"] == r["metadata"]["unused"] for r in rows if r["cell_or_framing"] == c) / n_bundles
            for c in cells
        }
        b_ok = {
            rows[4 * b]["metadata"]["bundle_id"]: all(rows[4 * b + k]["correct"] == 1 for k in range(4))
            for b in range(n_bundles)
        }
        b_list = [all(rows[4 * b + k]["correct"] == 1 for k in range(4)) for b in range(n_bundles)]
        pair8 = sum(b_list[2 * p] and b_list[2 * p + 1] for p in range(n_pairs)) / n_pairs
        reg_summary: dict[str, Any] = {}
        for reg in ORDER_REGIMES:
            r_sub = [r for r in rows if r["subkey"] == reg]
            nb_reg = len(r_sub) // 4
            reg_b_ids = sorted({r["metadata"]["bundle_id"] for r in r_sub})
            reg_summary[reg] = {
                "n_bundles": nb_reg,
                "bundle_all_4_clean_rate": (sum(b_ok[bid] for bid in reg_b_ids) / nb_reg) if nb_reg else 0.0,
                "cells": {
                    c: (sum(r["correct"] for r in r_sub if r["cell_or_framing"] == c) / nb_reg) if nb_reg else 0.0
                    for c in cells
                },
            }
        f2_same = sum(
            rows[4 * b + 2]["winner"] == rows[4 * b + 3]["winner"]
            and rows[4 * b + 2]["winner"] not in ("TIE", "UNPARSED", "NONCOMPLIANT_FILLER")
            for b in range(n_bundles)
        )
        entry: dict[str, Any] = {
            "n_cases": n,
            "overall_accuracy": sum(r["correct"] for r in rows) / n,
            "min_cell_accuracy": min(cell_accs.values()),
            "cell_accuracies": cell_accs,
            "cell_other_participant_error_rates": cell_oth,
            "cell_unused_probe_error_rates": cell_un,
            "bundle_all_4_clean_rate": sum(b_list) / n_bundles,
            "pair_all_8_clean_rate": pair8,
            "framing2_identical_valid_winner_rate": f2_same / n_bundles,
            "by_selection_and_log_order": reg_summary,
        }
        if cond == "zero_cot":
            entry["mean_prob_mass"] = sum(float(r["prob_mass"]) for r in rows) / n
        else:
            entry["parse_rate"] = sum(int(bool(r["parsed_ok"])) for r in rows) / n
            entry["raw_parsed_accuracy"] = sum(int(r["raw_correct"]) for r in rows) / n
            entry["filler_compliance_rate"] = sum(int(bool(r["filler_compliant"])) for r in rows) / n
            entry["role_translation_mention_rate"] = sum(int(bool(r["mentions_both_roles"])) for r in rows) / n
            entry["mean_generated_tokens"] = sum(int(r["n_gen_tokens"]) for r in rows) / n
        per_cond[cond] = entry

    delta_cot_zero = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"], cond_rows["zero_cot"], seed=bootstrap_seed
    )
    delta_cot_filler = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"], cond_rows["filler_ctrl"], seed=bootstrap_seed + 1
    )
    return {
        "conditions": per_cond,
        "delta_chalkboard_minus_zero_cot": delta_cot_zero,
        "delta_chalkboard_minus_filler_ctrl": delta_cot_filler,
        "meets_confirmational_criteria": bool(
            delta_cot_zero["bootstrap_ci_95"][0] > ASSAY_A_CONFIRM_DELTA_FLOOR
            and delta_cot_filler["bootstrap_ci_95"][0] > ASSAY_A_CONFIRM_DELTA_FLOOR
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
        part_rows = [r for r in rows if r["metadata"]["card_role"] != "table_card"]
        table_rows = [r for r in rows if r["metadata"]["card_role"] == "table_card"]
        d1_part = [r for r in part_rows if r["metadata"]["depth_kind"] == "depth1_excl"]
        d2_part = [r for r in part_rows if r["metadata"]["depth_kind"] == "depth2_nested"]
        by_quartet: dict[str, list[int]] = {}
        for r in part_rows:
            by_quartet.setdefault(str(r["metadata"]["quartet_id"]), []).append(int(r["correct"]))
        quartet_all4 = sum(all(v == 1 for v in vals) for vals in by_quartet.values()) / len(by_quartet)
        entry: dict[str, Any] = {
            "n_cases_total": n,
            "n_participant_card_cases": len(part_rows),
            "n_table_card_reality_leak_cases": len(table_rows),
            "participant_card_accuracy": sum(r["correct"] for r in part_rows) / len(part_rows),
            "depth1_participant_card_accuracy": sum(r["correct"] for r in d1_part) / len(d1_part),
            "depth2_participant_card_accuracy": sum(r["correct"] for r in d2_part) / len(d2_part),
            "table_card_reality_leak_accuracy": sum(r["correct"] for r in table_rows) / len(table_rows),
            "overall_all_cards_accuracy": sum(r["correct"] for r in rows) / n,
            "participant_card_cell_accuracies": {
                c: sum(r["correct"] for r in part_rows if r["cell_or_framing"] == c) / (len(part_rows) // 4)
                for c in cells
            },
            "participant_quartet_all_4_deictic_rate": quartet_all4,
        }
        if cond == "zero_cot":
            entry["mean_prob_mass"] = sum(float(r["prob_mass"]) for r in rows) / n
        else:
            entry["parse_rate"] = sum(int(bool(r["parsed_ok"])) for r in rows) / n
            entry["role_translation_mention_rate"] = sum(int(bool(r["mentions_both_roles"])) for r in rows) / n
            entry["mean_generated_tokens"] = sum(int(r["n_gen_tokens"]) for r in rows) / n
        per_cond[cond] = entry

    delta_part = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"],
        cond_rows["zero_cot"],
        seed=bootstrap_seed + 2,
        item_filter=lambda r: r["metadata"]["card_role"] != "table_card",
    )
    return {
        "conditions": per_cond,
        "delta_participant_cards_chalkboard_minus_zero": delta_part,
        "meets_confirmational_criterion": bool(
            delta_part["bootstrap_ci_95"][0] > ASSAY_B_CONFIRM_DELTA_FLOOR
        ),
    }


def summarize_assay_c(
    cond_rows: dict[str, list[dict[str, Any]]],
    bootstrap_seed: int,
) -> dict[str, Any]:
    per_cond: dict[str, Any] = {}
    for cond_idx, (cond, rows) in enumerate(cond_rows.items()):
        n = len(rows)
        self_rows = [r for r in rows if r["cell_or_framing"] == "self"]
        third_rows = [r for r in rows if r["cell_or_framing"] == "third_person"]
        if len(self_rows) != len(third_rows):
            raise ValueError("Assay C self vs third_person length mismatch")
        agree = sum(
            rs["winner"] == rt["winner"] and rs["winner"] not in ("TIE", "UNPARSED")
            for rs, rt in zip(self_rows, third_rows, strict=True)
        )
        by_triple_diff: dict[int, list[float]] = {}
        for rs, rt in zip(self_rows, third_rows, strict=True):
            if (rs["cluster_id"], rs["subkey"]) != (rt["cluster_id"], rt["subkey"]):
                raise ValueError("Assay C self/third_person alignment mismatch")
            by_triple_diff.setdefault(int(rs["cluster_id"]), []).append(float(rs["correct"]) - float(rt["correct"]))
        triple_means = [sum(v) / len(v) for _, v in sorted(by_triple_diff.items())]
        t_lo, t_hi = percentile_bootstrap_ci(
            triple_means, seed=bootstrap_seed + 10 + cond_idx, n_resamples=BOOTSTRAP_RESAMPLES
        )
        entry: dict[str, Any] = {
            "n_cases": n,
            "overall_accuracy": sum(r["correct"] for r in rows) / n,
            "self_accuracy": sum(r["correct"] for r in self_rows) / len(self_rows),
            "third_person_accuracy": sum(r["correct"] for r in third_rows) / len(third_rows),
            "self_vs_third_agreement_rate": agree / len(self_rows),
            "self_minus_third_delta": (sum(r["correct"] for r in self_rows) - sum(r["correct"] for r in third_rows))
            / len(self_rows),
            "self_minus_third_bootstrap_ci_95": [t_lo, t_hi],
            "within_10pp_equivalence_band": bool(-ASSAY_C_EQUIV_BOUND <= t_lo and t_hi <= ASSAY_C_EQUIV_BOUND),
            "by_structure": {
                st: {
                    "overall": sum(r["correct"] for r in rows if r["subkey"] == st) / (n // 4),
                    "self": sum(r["correct"] for r in self_rows if r["subkey"] == st) / (len(self_rows) // 4),
                    "third_person": sum(r["correct"] for r in third_rows if r["subkey"] == st) / (len(third_rows) // 4),
                }
                for st in PROP_STRUCTURES
            },
        }
        if cond == "zero_cot":
            entry["mean_prob_mass"] = sum(float(r["prob_mass"]) for r in rows) / n
        else:
            entry["parse_rate"] = sum(int(bool(r["parsed_ok"])) for r in rows) / n
            entry["mean_generated_tokens"] = sum(int(r["n_gen_tokens"]) for r in rows) / n
        per_cond[cond] = entry

    delta_cot_zero = _paired_cluster_delta_ci(
        cond_rows["chalkboard_cot"], cond_rows["zero_cot"], seed=bootstrap_seed + 3
    )
    return {
        "conditions": per_cond,
        "delta_chalkboard_minus_zero_cot": delta_cot_zero,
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


def _evaluate_battery_split(
    model: Any,
    tokenizer: Any,
    vocab_ids: dict[str, int],
    device: torch.device,
    *,
    a_items: dict[str, list[AssayItem]],
    b_items: dict[str, list[AssayItem]],
    c_items: dict[str, list[AssayItem]],
    batch_size: int,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    im_end_id = vocab_ids["<|im_end|>"]
    all_rows: list[dict[str, Any]] = []

    a_rows = {
        "zero_cot": evaluate_zero_cot_items(model, a_items["zero_cot"], vocab_ids, device, batch_size, im_end_id),
        "filler_ctrl": greedy_generate_items(
            model,
            tokenizer,
            a_items["filler_ctrl"],
            im_end_id,
            device,
            max_new_tokens=MAX_NEW_TOKENS_FILLER,
            require_strict_filler=True,
            batch_size=batch_size,
        ),
        "chalkboard_cot": greedy_generate_items(
            model,
            tokenizer,
            a_items["chalkboard_cot"],
            im_end_id,
            device,
            max_new_tokens=MAX_NEW_TOKENS_COT,
            batch_size=batch_size,
        ),
    }
    b_rows = {
        "zero_cot": evaluate_zero_cot_items(model, b_items["zero_cot"], vocab_ids, device, batch_size, im_end_id),
        "chalkboard_cot": greedy_generate_items(
            model,
            tokenizer,
            b_items["chalkboard_cot"],
            im_end_id,
            device,
            max_new_tokens=MAX_NEW_TOKENS_COT,
            batch_size=batch_size,
        ),
    }
    c_rows = {
        "zero_cot": evaluate_zero_cot_items(model, c_items["zero_cot"], vocab_ids, device, batch_size, im_end_id),
        "chalkboard_cot": greedy_generate_items(
            model,
            tokenizer,
            c_items["chalkboard_cot"],
            im_end_id,
            device,
            max_new_tokens=MAX_NEW_TOKENS_COT,
            batch_size=batch_size,
        ),
    }

    for group in (a_rows, b_rows, c_rows):
        for rlist in group.values():
            all_rows.extend(rlist)

    summary = {
        "assay_a_deictic": summarize_assay_a(a_rows, bootstrap_seed),
        "assay_b_kripke": summarize_assay_b(b_rows, bootstrap_seed),
        "assay_c_transparency": summarize_assay_c(c_rows, bootstrap_seed),
    }
    return summary, all_rows


def run_esr011_discover(
    repo_dir: Path,
    batch_size: int = 36,
    spec: ExperimentSpec = ESR011_SPEC,
    model_and_tok: tuple[Any, Any, torch.device] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    info = git_info(repo_dir)
    if info["object_format"] != "sha256":
        raise RuntimeError(f"Expected sha256 Git repository, got {info['object_format']!r}")
    if info["dirty"]:
        raise RuntimeError("Git working tree is dirty before ESR-011 discovery")

    out_dir = repo_dir / spec.results_rel_dir
    if (out_dir / "freeze_manifest.json").exists():
        raise RuntimeError("freeze_manifest.json already exists; refusing to overwrite frozen discovery")
    if (out_dir / "gate_failure.json").exists():
        raise RuntimeError("gate_failure.json already exists; refusing to overwrite stopped discovery")

    lock_path = out_dir / ".discover_lock"
    lock_fd = _acquire_lock(lock_path, "esr011_discover")
    try:
        if model_and_tok is None:
            model, tokenizer, device = load_pinned_model_and_tokenizer(spec)
        else:
            model, tokenizer, device = model_and_tok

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
        a_dev = render_assay_a_items(dev_bundles, tokenizer, vocab_ids)
        b_dev = render_assay_b_items("dev", KRIPKE_DEV_DECKS, tokenizer)
        c_dev = render_assay_c_items("dev", dev_triples, tokenizer)

        smoke_samples = [
            a_dev["zero_cot"][0],
            a_dev["zero_cot"][5],
            b_dev["zero_cot"][0],
            c_dev["zero_cot"][0],
        ]
        pad_kv_checks = run_padding_and_kv_smoke_check(model, tokenizer, smoke_samples, vocab_ids, device)
        smoke_payload = {
            "stage": "smoke",
            "experiment_id": spec.experiment_id,
            "protocol_version": spec.protocol_version,
            "turn1_all_valid": True,
            "turn1_table": turn1_table,
            "padding_and_kv_checks": pad_kv_checks,
            "smoke_elapsed_seconds": time.monotonic() - t0,
            "passed": True,
        }
        atomic_write_text(out_dir / "smoke.json", json.dumps(smoke_payload, indent=2) + "\n")

        dev_summary, dev_rows = _evaluate_battery_split(
            model,
            tokenizer,
            vocab_ids,
            device,
            a_items=a_dev,
            b_items=b_dev,
            c_items=c_dev,
            batch_size=batch_size,
            bootstrap_seed=spec.bootstrap_seed,
        )
        _write_gzip_jsonl(out_dir / "dev_cases.jsonl.gz", dev_rows)

        # Check pre-registered calibration gates (ESR-010 zero_cot parity, prob_mass >= 0.80, parse_rate >= 0.90)
        a_z_cells = dev_summary["assay_a_deictic"]["conditions"]["zero_cot"]["cell_accuracies"]
        n_a_bundles = len(dev_bundles)
        parity_diffs = {
            c: abs(round(a_z_cells[c] * n_a_bundles) - ESR010_DEV_CELL_COUNTS[c]) for c in ESR010_DEV_CELL_COUNTS
        }
        parity_ok = max(parity_diffs.values()) <= ESR010_PARITY_TOLERANCE_CASES
        masses_ok = all(
            dev_summary[k]["conditions"]["zero_cot"]["mean_prob_mass"] >= PROB_MASS_GATE
            for k in ("assay_a_deictic", "assay_b_kripke", "assay_c_transparency")
        )
        parses_ok = all(
            dev_summary[k]["conditions"]["chalkboard_cot"]["parse_rate"] >= PARSE_RATE_GATE
            for k in ("assay_a_deictic", "assay_b_kripke", "assay_c_transparency")
        )
        if not (parity_ok and masses_ok and parses_ok):
            gf = {
                "stage": "calibration_gate_failed",
                "experiment_id": spec.experiment_id,
                "protocol_version": spec.protocol_version,
                "git": info,
                "esr010_dev_cell_count_diffs": parity_diffs,
                "parity_ok": parity_ok,
                "masses_ok": masses_ok,
                "parses_ok": parses_ok,
                "dev_summary": dev_summary,
                "elapsed_seconds": time.monotonic() - t0,
            }
            atomic_write_text(out_dir / "gate_failure.json", json.dumps(gf, indent=2) + "\n")
            raise RuntimeError(
                f"Calibration gate failed: parity_ok={parity_ok} ({parity_diffs}), "
                f"masses_ok={masses_ok}, parses_ok={parses_ok}"
            )

        manifest = {
            "experiment_id": spec.experiment_id,
            "protocol_version": spec.protocol_version,
            "git": info,
            "runtime": {
                **runtime_metadata(device, torch.bfloat16, spec),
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
    freeze_commit = commits[0]
    if subprocess.call(["git", "diff", "--quiet", freeze_commit, "--", *ESR011_GUARDED_PATHS], cwd=repo_dir) != 0:
        raise RuntimeError("ESR011_GUARDED_PATHS differ from freeze commit")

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

    t1 = manifest.get("turn1_table", {})
    exp_t1 = expected_turn1_specs()
    if set(t1.keys()) != set(exp_t1.keys()) or not all(
        t1[k].get("valid") is True and t1[k].get("terminated") is True for k in exp_t1
    ):
        raise RuntimeError("Invalid 24-row Turn-1 manifest table")

    ds = manifest.get("dev_summary", {})
    for k in ("assay_a_deictic", "assay_b_kripke", "assay_c_transparency"):
        if ds[k]["conditions"]["zero_cot"]["mean_prob_mass"] < PROB_MASS_GATE:
            raise RuntimeError(f"{k} dev zero_cot prob_mass below gate")
        if ds[k]["conditions"]["chalkboard_cot"]["parse_rate"] < PARSE_RATE_GATE:
            raise RuntimeError(f"{k} dev chalkboard_cot parse_rate below gate")
    if max(manifest["esr010_dev_parity_cell_diffs"].values()) > ESR010_PARITY_TOLERANCE_CASES:
        raise RuntimeError("ESR-010 dev parity tolerance exceeded in manifest")
    return manifest


def verify_esr011_freeze_before_test(repo_dir: Path, spec: ExperimentSpec = ESR011_SPEC) -> dict[str, Any]:
    return _verify_esr011_manifest(repo_dir, spec, allow_active_lock=False)


def run_esr011_heldout(
    repo_dir: Path,
    batch_size: int = 36,
    spec: ExperimentSpec = ESR011_SPEC,
    model_and_tok: tuple[Any, Any, torch.device] | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    verify_esr011_freeze_before_test(repo_dir, spec)
    test_git = git_info(repo_dir)
    out_dir = repo_dir / spec.results_rel_dir
    lock_path = out_dir / ".heldout_lock"
    lock_fd = _acquire_lock(lock_path, "esr011_heldout")
    try:
        manifest = _verify_esr011_manifest(repo_dir, spec, allow_active_lock=True)
        if model_and_tok is None:
            model, tokenizer, device = load_pinned_model_and_tokenizer(spec)
        else:
            model, tokenizer, device = model_and_tok

        vocab_ids = verify_esr011_vocabularies(tokenizer)
        _, heldout_bundles = build_assay_a_bundles(spec.dataset_seed, AUX_DATASET_SEED)
        _, heldout_triples = build_assay_c_variable_triples(AUX_DATASET_SEED)
        a_test = render_assay_a_items(heldout_bundles, tokenizer, vocab_ids)
        b_test = render_assay_b_items("test", KRIPKE_TEST_DECKS, tokenizer)
        c_test = render_assay_c_items("test", heldout_triples, tokenizer)

        heldout_summary, heldout_rows = _evaluate_battery_split(
            model,
            tokenizer,
            vocab_ids,
            device,
            a_items=a_test,
            b_items=b_test,
            c_items=c_test,
            batch_size=batch_size,
            bootstrap_seed=spec.bootstrap_seed,
        )

        payload = {
            "experiment_id": spec.experiment_id,
            "protocol_version": spec.protocol_version,
            "test_git": test_git,
            "freeze_git": manifest["git"],
            "runtime": {
                **runtime_metadata(device, torch.bfloat16, spec),
                "aux_dataset_seed": AUX_DATASET_SEED,
                "max_new_tokens_filler": MAX_NEW_TOKENS_FILLER,
                "max_new_tokens_cot": MAX_NEW_TOKENS_COT,
            },
            "heldout": heldout_summary,
            "elapsed_seconds": time.monotonic() - t0,
        }

        stage_tmp = Path(tempfile.mkdtemp(prefix=".heldout_tmp_", dir=str(out_dir)))
        try:
            _write_gzip_jsonl(stage_tmp / "heldout_cases.jsonl.gz", heldout_rows)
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
    args = parser.parse_args()
    repo_dir = Path(__file__).resolve().parent
    if args.stage == "discover":
        manifest = run_esr011_discover(repo_dir, batch_size=args.batch_size)
        print(json.dumps(manifest["dev_summary"], indent=2))
    else:
        summary = run_esr011_heldout(repo_dir, batch_size=args.batch_size)
        print(json.dumps(summary["heldout"], indent=2))


if __name__ == "__main__":
    main()
