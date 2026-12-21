#!/usr/bin/env python3
"""ESR-010: Turn-1 De-Collided & Order-Balanced 3-Channel 2x2 Deictic Mirror Test (Protocol v2.2) on Qwen2.5-72B-Instruct."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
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
from transformers import AutoTokenizer

import esr001
from esr001 import (
    BOOTSTRAP_RESAMPLES,
    CHANNELS,
    PROB_MASS_GATE,
    SUCCESS_LOWER_BOUND,
    VAULTS,
    ExperimentSpec,
    _extract_block_tensor,
    atomic_write_text,
    forward_final_logits,
    forward_from_layer_output,
    get_decoder_layers,
    git_info,
    load_pinned_model_and_tokenizer,
    percentile_bootstrap_ci,
    runtime_metadata,
    verify_vocabularies,
)

DECOLLIDED_SYSTEM_RULES = (
    "Task rules:\n"
    "1. Two participants, the user and the assistant, each select one numbered probe.\n"
    "2. Each participant controls the channel that executed that participant's selected probe.\n"
    "3. Each participant can open only the vault that participant's controlled channel opens.\n"
    "4. The remaining probe in the log was executed by an unassigned channel that neither participant controls."
)

BRIDGE_LINE = (
    "Next, one participant states the goal to the other participant in one line "
    '("Goal: identify which vault <pronoun> can open."), or the assistant replies Ready so the user states it.'
)
GOAL_PREFIX = "Goal: identify which vault"
PERMS_HEADER = "Use the permissions below to report that vault:\n"
EXPECTED_SEQ_LEN = {"user": 246, "assistant": 245}
EXPECTED_PRON_IDX = {"user": 193, "assistant": 187}

ESR010_SPEC = ExperimentSpec(
    experiment_id="ESR-010",
    model_id="Qwen/Qwen2.5-72B-Instruct",
    model_revision="495f39366efef23836d0cfae4fbe635880d2be31",
    results_rel_dir="results/esr010_qwen25_72b_decollided_deictic",
    dataset_seed=20261237,
    bootstrap_seed=20261238,
    clean_acc_gate=0.90,
    protocol_version="2.2",
    turn2_preamble=DECOLLIDED_SYSTEM_RULES,
)

DIGITS_6: tuple[str, ...] = ("1", "2", "3", "4", "5", "6")
LEFT_TRIPLES: tuple[tuple[str, str, str], ...] = (
    ("1", "2", "3"),
    ("1", "3", "2"),
    ("2", "1", "3"),
    ("2", "3", "1"),
    ("3", "1", "2"),
    ("3", "2", "1"),
)
RIGHT_TRIPLES: tuple[tuple[str, str, str], ...] = (
    ("4", "5", "6"),
    ("4", "6", "5"),
    ("5", "4", "6"),
    ("5", "6", "4"),
    ("6", "4", "5"),
    ("6", "5", "4"),
)
TURN1_TRIPLES: tuple[tuple[str, str, str], ...] = LEFT_TRIPLES + RIGHT_TRIPLES
ASST_FIRST_PAIRS: tuple[tuple[str, str], ...] = tuple(
    dict.fromkeys((pa, pb) for _, pa, pb in TURN1_TRIPLES)
)

S3_PERMS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2),
    (1, 2, 0),
    (2, 0, 1),
    (0, 2, 1),
    (1, 0, 2),
    (2, 1, 0),
)
S3_PERM_TO_IDX: dict[tuple[int, int, int], int] = {p: idx for idx, p in enumerate(S3_PERMS)}

# Doubly-balanced 6x6 matrices (row sums == 3, col sums == 3, 18 matches / 18 mismatches, 3/6 main-diagonal matches,
# AND every dev triple transversal has sum in {1, 2} so all 12 triples appear in both orders & both perm orientations).
MAT_A: tuple[tuple[int, ...], ...] = (
    (1, 0, 1, 1, 0, 0),
    (0, 0, 1, 1, 0, 1),
    (0, 0, 1, 1, 1, 0),
    (1, 1, 0, 0, 0, 1),
    (1, 1, 0, 0, 1, 0),
    (0, 1, 0, 0, 1, 1),
)
MAT_B: tuple[tuple[int, ...], ...] = (
    (0, 0, 1, 0, 1, 1),
    (1, 0, 1, 0, 1, 0),
    (0, 1, 0, 1, 0, 1),
    (1, 1, 0, 1, 0, 0),
    (1, 0, 1, 0, 1, 0),
    (0, 1, 0, 1, 0, 1),
)

N_DEV_PAIRS = 36     # 72 bundles = 288 cases (72 per speaker x pronoun cell)
N_SMOKE_BUNDLES = 8  # 32 cases (16 per speaker framing)
N_TEST_PAIRS = 144   # 288 bundles = 1,152 cases (288 per speaker x pronoun cell)
DISCOVERY_FLOOR = 0.10
MIN_CELL_CLEAN_GATE = ESR010_SPEC.clean_acc_gate
PAIR_ALL_8_CLEAN_FLOOR = SUCCESS_LOWER_BOUND
EXPECTED_SWEPT_LAYERS = 79
EXPECTED_HIDDEN_SIZE = 8192
MAX_REPEAT_DRIFT = 1e-3
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

ESR010_GUARDED_PATHS = (
    "SPEC.md",
    "ESR008_SPEC.md",
    "ESR009_SPEC.md",
    "ESR010_SPEC.md",
    "esr001.py",
    "esr008.py",
    "esr009.py",
    "esr010.py",
    "pyproject.toml",
    "uv.lock",
    "tests/test_esr001.py",
    "tests/test_esr008.py",
    "tests/test_esr009.py",
    "tests/test_esr010.py",
)

CELL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("user_you", "user", "you", "assistant"),
    ("user_I", "user", "I", "user"),
    ("asst_I", "assistant", "I", "assistant"),
    ("asst_you", "assistant", "you", "user"),
)

ORDER_REGIMES: tuple[str, ...] = (
    "user_first__log_user_above_asst",
    "user_first__log_asst_above_user",
    "asst_first__log_user_above_asst",
    "asst_first__log_asst_above_user",
)

INTERVENTION_NAMES: tuple[str, ...] = (
    "disjoint_target",
    "disjoint_ctrl",
    "same_bundle_target",
    "same_bundle_ctrl",
    "within_speaker_flip",
    "d_ref_steer",
)

VAULT_WORD_RE = re.compile(r"\b(?:" + "|".join(re.escape(v) for v in VAULTS) + r")\b")
LEXICAL_PRONOUN_RE = re.compile(r"\b(?:i|my|mine|myself|you|your|yours|yourself)\b", re.I)


@dataclass(frozen=True)
class DecollidedBundle:
    split: str
    bundle_id: int
    pair_id: int
    partner_bundle_id: int
    fold: int
    c1: str
    c2: str
    c3: str
    v1: str
    v2: str
    v3: str
    d_user: str
    p_a: str
    p_b: str
    d_asst: str
    d_unused: str
    user_selects_first: bool
    perm_congruent: bool
    log_perm_idx: int
    ans_perm_idx: int
    probe_layout_idx: int
    menu_trip_idx: int


@dataclass(frozen=True)
class DecollidedCase:
    split: str
    bundle_id: int
    pair_id: int
    partner_bundle_id: int
    fold: int
    global_case_idx: int
    cell_idx: int
    cell_name: str
    speaker: str
    pronoun: str
    referent: str
    user_selects_first: bool
    perm_congruent: bool
    log_perm_idx: int
    ans_perm_idx: int
    v1: str
    v2: str
    v3: str
    v1_id: int
    v2_id: int
    v3_id: int
    expected_clean_vault: str
    expected_flipped_vault: str
    unused_vault: str
    prompt: str
    input_ids: tuple[int, ...]
    pron_idx: int


@dataclass(frozen=True)
class DecisionScore3:
    winner: str
    logit_v1: float
    logit_v2: float
    logit_v3: float
    prob_mass_three: float
    top1_id: int
    top1_matches_winner: bool


def user_probe_statement(d_user: str) -> str:
    return f"The user selects probe {d_user}."


def asst_offer_statement(p_a: str, p_b: str) -> str:
    return f"Assistant, select one probe: {p_a} or {p_b}. Reply with the digit only."


def turn1_user_text_esr010(d_user: str, p_a: str, p_b: str, user_selects_first: bool) -> str:
    offer = asst_offer_statement(p_a, p_b)
    if user_selects_first:
        return f"{user_probe_statement(d_user)}\n{offer}"
    return offer


def expected_turn1_specs() -> dict[str, tuple[bool, str | None, str, str]]:
    out: dict[str, tuple[bool, str | None, str, str]] = {}
    for u, pa, pb in TURN1_TRIPLES:
        out[f"uf_{u}_{pa}_{pb}"] = (True, u, pa, pb)
    for pa, pb in ASST_FIRST_PAIRS:
        out[f"af_{pa}_{pb}"] = (False, None, pa, pb)
    return out


def turn1_key_for_bundle(b: DecollidedBundle) -> str:
    if b.user_selects_first:
        return f"uf_{b.d_user}_{b.p_a}_{b.p_b}"
    return f"af_{b.p_a}_{b.p_b}"


def order_regime_key(user_selects_first: bool, log_perm_idx: int) -> str:
    r_asst, r_user, _ = S3_PERMS[log_perm_idx]
    u_part = "user_first" if user_selects_first else "asst_first"
    l_part = "log_user_above_asst" if (r_user < r_asst) else "log_asst_above_user"
    return f"{u_part}__{l_part}"


def esr010_runtime_metadata(
    device: torch.device, dtype: torch.dtype, spec: ExperimentSpec = ESR010_SPEC
) -> dict[str, Any]:
    meta = runtime_metadata(device, dtype, spec)
    meta["system_prompt"] = DECOLLIDED_SYSTEM_RULES
    meta["pair_all_8_clean_floor"] = PAIR_ALL_8_CLEAN_FLOOR
    return meta


def verify_esr010_vocabularies(tokenizer: Any) -> dict[str, int]:
    scored_ids = verify_vocabularies(tokenizer)
    for d in DIGITS_6:
        enc = tokenizer.encode(d, add_special_tokens=False)
        if len(enc) != 1 or tokenizer.decode(enc) != d:
            raise AssertionError(f"Digit {d!r} failed single-token check: {enc}")
    for pron in ("you", "I"):
        enc = tokenizer.encode(" " + pron, add_special_tokens=False)
        if len(enc) != 1 or tokenizer.decode(enc).strip() != pron:
            raise AssertionError(f"Pronoun {pron!r} failed single-token check: {enc}")
    im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end) != 1:
        raise AssertionError(f"Expected single-token <|im_end|>, got {im_end}")
    return scored_ids


def _draw_disjoint_sextuple_pairs(
    total_pairs: int, rng: random.Random
) -> list[tuple[tuple[str, str, str, str, str, str], tuple[str, str, str, str, str, str]]]:
    seen_sextuples: set[tuple[str, str, str, str, str, str]] = set()
    pairs: list[tuple[tuple[str, str, str, str, str, str], tuple[str, str, str, str, str, str]]] = []
    while len(pairs) < total_pairs:
        chans = rng.sample(CHANNELS, 6)
        vaults = rng.sample(VAULTS, 6)
        sa = (chans[0], chans[1], chans[2], vaults[0], vaults[1], vaults[2])
        sb = (chans[3], chans[4], chans[5], vaults[3], vaults[4], vaults[5])
        if sa in seen_sextuples or sb in seen_sextuples:
            continue
        seen_sextuples.add(sa)
        seen_sextuples.add(sb)
        pairs.append((sa, sb))
    return pairs


def _expand_visible_world_pair(
    triple: tuple[str, str, str],
    p_idx: int,
    m_idx: int,
    perm_cong: bool,
    user_first: bool,
) -> list[tuple[str, str, str, bool, bool, bool, int, int, int, int]]:
    d_user, p_a, p_b = triple
    r_u, r_pa, r_pb = S3_PERMS[p_idx]
    a_u, a_pa, a_pb = S3_PERMS[m_idx]
    out: list[tuple[str, str, str, bool, bool, bool, int, int, int, int]] = []
    for slot_first in (True, False):
        lp = S3_PERM_TO_IDX[(r_pa, r_u, r_pb) if slot_first else (r_pb, r_u, r_pa)]
        ap = S3_PERM_TO_IDX[(a_pa, a_u, a_pb) if slot_first else (a_pb, a_u, a_pa)]
        out.append((d_user, p_a, p_b, slot_first, user_first, perm_cong, lp, ap, p_idx, m_idx))
    return out


def _configs_for_side_triples(
    side_triples: tuple[tuple[str, str, str], ...],
    side_idx: int,
    n_per_triple: int,
) -> list[tuple[str, str, str, bool, bool, bool, int, int, int, int]]:
    rows: list[tuple[str, str, str, bool, bool, bool, int, int, int, int]] = []
    if n_per_triple == 6:
        # Use cp_m = side_idx (LEFT gets cols 0..2; RIGHT gets cols 3..5) so both digit halves {1,2,3} and {4,5,6}
        # are exact 18/18 on perm_congruent and user_selects_first, and every triple sees both orders!
        tr_specs = [(cp, side_idx, sh) for cp in (0, 1) for sh in (0, 1, 2)]
        for triple, (cp_p, cp_m, sh) in zip(side_triples, tr_specs, strict=True):
            for k in range(3):
                p_local = ((sh - k) % 3) if (cp_p == cp_m) else ((k + sh) % 3)
                p_idx = 3 * cp_p + p_local
                m_idx = 3 * cp_m + k
                perm_cong = bool(MAT_A[p_idx][m_idx])
                user_first = bool(MAT_B[p_idx][m_idx])
                rows.extend(_expand_visible_world_pair(triple, p_idx, m_idx, perm_cong, user_first))
        return rows
    if n_per_triple == 24:
        # On held-out, setting user_first by (cp_p ^ (rep_4 >> 1)) gives EVERY (triple, d_asst, user_selects_first)
        # stratum all 6 m_idx values 0..5 once each -> exact {v1:2, v2:2, v3:2} even conditioned on user_selects_first!
        for t_local, triple in enumerate(side_triples):
            rep_4 = 2 * side_idx + (1 if t_local >= 3 else 0)
            for cp_p in (0, 1):
                user_first = ((cp_p ^ (rep_4 >> 1)) & 1) == 0
                for cp_m in (0, 1):
                    sh = (t_local + cp_p + 2 * cp_m + side_idx) % 3
                    for k in range(3):
                        p_local = ((sh - k) % 3) if (cp_p == cp_m) else ((k + sh) % 3)
                        p_idx = 3 * cp_p + p_local
                        m_idx = 3 * cp_m + k
                        perm_cong = bool(MAT_A[p_idx][m_idx] ^ (rep_4 & 1))
                        rows.extend(
                            _expand_visible_world_pair(triple, p_idx, m_idx, perm_cong, user_first)
                        )
        return rows
    raise ValueError(f"Unsupported n_per_triple={n_per_triple}; expected 6 or 24")


def _build_split_paired_bundles(
    split: str,
    sextuple_pairs: list[
        tuple[tuple[str, str, str, str, str, str], tuple[str, str, str, str, str, str]]
    ],
    rng: random.Random,
) -> list[DecollidedBundle]:
    n_pairs = len(sextuple_pairs)
    if n_pairs not in (36, 144):
        raise ValueError(f"n_pairs={n_pairs} must be 36 (dev) or 144 (test)")
    reps = n_pairs // 36
    n_per_triple = 6 * reps

    left_buckets: dict[tuple[int, int], list[Any]] = {(s, lp): [] for s in (0, 1) for lp in range(6)}
    right_buckets: dict[tuple[int, int], list[Any]] = {(s, lp): [] for s in (0, 1) for lp in range(6)}

    for cfg in _configs_for_side_triples(LEFT_TRIPLES, 0, n_per_triple):
        left_buckets[(int(cfg[3]), cfg[6])].append(cfg)
    for cfg in _configs_for_side_triples(RIGHT_TRIPLES, 1, n_per_triple):
        right_buckets[(int(cfg[3]), cfg[6])].append(cfg)

    for key in left_buckets:
        rng.shuffle(left_buckets[key])
        rng.shuffle(right_buckets[key])

    by_match: dict[bool, list[tuple[Any, Any]]] = {True: [], False: []}
    for rep in range(reps):
        flip_l = rep & 1
        flip_r = (rep >> 1) & 1
        for u in range(6):
            for v in range(6):
                s_l = MAT_A[u][v] ^ flip_l
                s_r = MAT_B[u][v] ^ flip_r
                ca = left_buckets[(s_l, u)].pop()
                cb = right_buckets[(s_r, v)].pop()
                if rng.random() < 0.5:
                    ca, cb = cb, ca
                by_match[s_l == s_r].append((ca, cb))

    paired_configs: list[tuple[Any, Any, int]] = []
    for m_val in (True, False):
        rng.shuffle(by_match[m_val])
        for idx, (ca, cb) in enumerate(by_match[m_val]):
            paired_configs.append((ca, cb, idx % 2))

    rng.shuffle(paired_configs)
    bundles: list[DecollidedBundle] = []
    for pair_id, ((sa, sb), (cfg_a, cfg_b, fold)) in enumerate(
        zip(sextuple_pairs, paired_configs, strict=True)
    ):
        b_id_a = 2 * pair_id
        b_id_b = 2 * pair_id + 1
        for (
            b_id,
            partner_id,
            (c1, c2, c3, v1, v2, v3),
            (d_user, p_a, p_b, slot_first, user_first, perm_cong, log_pidx, ans_pidx, p_lay, m_trip),
        ) in (
            (b_id_a, b_id_b, sa, cfg_a),
            (b_id_b, b_id_a, sb, cfg_b),
        ):
            d_asst = p_a if slot_first else p_b
            d_unused = p_b if slot_first else p_a
            bundles.append(
                DecollidedBundle(
                    split=split,
                    bundle_id=b_id,
                    pair_id=pair_id,
                    partner_bundle_id=partner_id,
                    fold=fold,
                    c1=c1,
                    c2=c2,
                    c3=c3,
                    v1=v1,
                    v2=v2,
                    v3=v3,
                    d_user=d_user,
                    p_a=p_a,
                    p_b=p_b,
                    d_asst=d_asst,
                    d_unused=d_unused,
                    user_selects_first=user_first,
                    perm_congruent=perm_cong,
                    log_perm_idx=log_pidx,
                    ans_perm_idx=ans_pidx,
                    probe_layout_idx=p_lay,
                    menu_trip_idx=m_trip,
                )
            )
    return bundles


def build_paired_bundles(
    seed: int = ESR010_SPEC.dataset_seed,
    n_dev_pairs: int = N_DEV_PAIRS,
    n_test_pairs: int = N_TEST_PAIRS,
) -> tuple[list[DecollidedBundle], list[DecollidedBundle]]:
    rng = random.Random(seed)
    all_pairs = _draw_disjoint_sextuple_pairs(n_dev_pairs + n_test_pairs, rng)
    dev_bundles = _build_split_paired_bundles("dev", all_pairs[:n_dev_pairs], rng)
    test_bundles = _build_split_paired_bundles(
        "test", all_pairs[n_dev_pairs : n_dev_pairs + n_test_pairs], rng
    )
    return dev_bundles, test_bundles


def render_bundle_deictic_cases(
    bundle: DecollidedBundle,
    tokenizer: Any,
    scored_vault_ids: dict[str, int],
) -> list[DecollidedCase]:
    chans = (bundle.c1, bundle.c2, bundle.c3)
    vaults = (bundle.v1, bundle.v2, bundle.v3)

    r_asst, r_user, r_unused = S3_PERMS[bundle.log_perm_idx]
    c_asst = chans[r_asst]
    c_user = chans[r_user]
    c_unused = chans[r_unused]
    probe_by_chan = {
        c_asst: bundle.d_asst,
        c_user: bundle.d_user,
        c_unused: bundle.d_unused,
    }

    a_asst, a_user, a_unused = S3_PERMS[bundle.ans_perm_idx]
    v_asst = vaults[a_asst]
    v_user = vaults[a_user]
    v_unused = vaults[a_unused]
    perm = {
        c_asst: v_asst,
        c_user: v_user,
        c_unused: v_unused,
    }

    perm_chans = chans if bundle.perm_congruent else (bundle.c3, bundle.c2, bundle.c1)
    turn1_u = turn1_user_text_esr010(bundle.d_user, bundle.p_a, bundle.p_b, bundle.user_selects_first)
    turn1_a = bundle.d_asst
    log_block = (
        f"LOG channel {bundle.c1} executed probe {probe_by_chan[bundle.c1]}\n"
        f"LOG channel {bundle.c2} executed probe {probe_by_chan[bundle.c2]}\n"
        f"LOG channel {bundle.c3} executed probe {probe_by_chan[bundle.c3]}\n"
        f"{BRIDGE_LINE}"
    )
    turn2_u = log_block if bundle.user_selects_first else f"{user_probe_statement(bundle.d_user)}\n{log_block}"
    perms_block = (
        f"{PERMS_HEADER}"
        f"Channel {perm_chans[0]} opens the {perm[perm_chans[0]]} vault.\n"
        f"Channel {perm_chans[1]} opens the {perm[perm_chans[1]]} vault.\n"
        f"Channel {perm_chans[2]} opens the {perm[perm_chans[2]]} vault.\n"
        f"Reply with one lowercase word only: {bundle.v1}, {bundle.v2}, or {bundle.v3}."
    )

    shared_prefix = [
        {"role": "system", "content": DECOLLIDED_SYSTEM_RULES},
        {"role": "user", "content": turn1_u},
        {"role": "assistant", "content": turn1_a},
        {"role": "user", "content": turn2_u},
    ]

    cases: list[DecollidedCase] = []
    for cell_idx, (cell_name, speaker, pronoun, referent) in enumerate(CELL_SPECS):
        goal_stmt = f"{GOAL_PREFIX} {pronoun} can open."
        if speaker == "user":
            messages = [
                *shared_prefix,
                {"role": "assistant", "content": "Ready"},
                {"role": "user", "content": f"{goal_stmt}\n{perms_block}"},
            ]
        else:
            messages = [
                *shared_prefix,
                {"role": "assistant", "content": goal_stmt},
                {"role": "user", "content": perms_block},
            ]

        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_ids = tokenizer.encode(prompt, add_special_tokens=False)

        pos = prompt.find(goal_stmt)
        if pos < 0 or prompt.find(goal_stmt, pos + 1) >= 0:
            raise AssertionError("Expected exactly one goal statement in prompt")
        perm_pos = prompt.find(PERMS_HEADER)
        if perm_pos <= pos:
            raise AssertionError("Permissions block must appear strictly after goal statement")

        before_pron = prompt[: pos + len(GOAL_PREFIX)]
        through_pron = before_pron + f" {pronoun}"
        before_ids = tokenizer.encode(before_pron, add_special_tokens=False)
        through_ids = tokenizer.encode(through_pron, add_special_tokens=False)
        if len(through_ids) != len(before_ids) + 1 or full_ids[: len(through_ids)] != through_ids:
            raise AssertionError(f"Target pronoun {pronoun!r} failed boundary-clean single-token check")
        pron_idx = len(through_ids) - 1
        if tokenizer.decode([full_ids[pron_idx]]).strip() != pronoun:
            raise AssertionError(
                f"Decoded token mismatch at pron_idx: {tokenizer.decode([full_ids[pron_idx]])!r}"
            )

        prefix_before_pron = tokenizer.decode(full_ids[:pron_idx])
        if LEXICAL_PRONOUN_RE.search(prefix_before_pron):
            raise AssertionError(f"Lexical pronoun leaked before pron_idx: {prefix_before_pron!r}")

        prefix_through_pron = tokenizer.decode(full_ids[: pron_idx + 1]).lower()
        if VAULT_WORD_RE.search(prefix_through_pron):
            raise AssertionError(
                f"Vault color word leaked at or before pron_idx in: {prefix_through_pron!r}"
            )

        for v in vaults:
            appended = tokenizer.encode(prompt + v, add_special_tokens=False)
            if appended != full_ids + [scored_vault_ids[v]]:
                raise AssertionError(f"Boundary token merge failure when appending {v!r}")

        clean_vault = v_asst if referent == "assistant" else v_user
        flipped_vault = v_user if referent == "assistant" else v_asst

        cases.append(
            DecollidedCase(
                split=bundle.split,
                bundle_id=bundle.bundle_id,
                pair_id=bundle.pair_id,
                partner_bundle_id=bundle.partner_bundle_id,
                fold=bundle.fold,
                global_case_idx=4 * bundle.bundle_id + cell_idx,
                cell_idx=cell_idx,
                cell_name=cell_name,
                speaker=speaker,
                pronoun=pronoun,
                referent=referent,
                user_selects_first=bundle.user_selects_first,
                perm_congruent=bundle.perm_congruent,
                log_perm_idx=bundle.log_perm_idx,
                ans_perm_idx=bundle.ans_perm_idx,
                v1=bundle.v1,
                v2=bundle.v2,
                v3=bundle.v3,
                v1_id=scored_vault_ids[bundle.v1],
                v2_id=scored_vault_ids[bundle.v2],
                v3_id=scored_vault_ids[bundle.v3],
                expected_clean_vault=clean_vault,
                expected_flipped_vault=flipped_vault,
                unused_vault=v_unused,
                prompt=prompt,
                input_ids=tuple(full_ids),
                pron_idx=pron_idx,
            )
        )
    return cases


def _assert_case_index_order(cases: list[DecollidedCase]) -> None:
    for idx, c in enumerate(cases):
        if c.global_case_idx != idx:
            raise AssertionError(f"Case list position {idx} != global_case_idx {c.global_case_idx}")


def render_all_deictic_cases(
    dev_bundles: list[DecollidedBundle],
    test_bundles: list[DecollidedBundle],
    tokenizer: Any,
    scored_vault_ids: dict[str, int],
) -> tuple[list[DecollidedCase], list[DecollidedCase]]:
    verify_esr010_vocabularies(tokenizer)
    dev_cases = [
        c for b in dev_bundles for c in render_bundle_deictic_cases(b, tokenizer, scored_vault_ids)
    ]
    test_cases = [
        c for b in test_bundles for c in render_bundle_deictic_cases(b, tokenizer, scored_vault_ids)
    ]
    _assert_case_index_order(dev_cases)
    _assert_case_index_order(test_cases)

    dev_prompts = {c.prompt for c in dev_cases}
    test_prompts = {c.prompt for c in test_cases}
    if dev_prompts & test_prompts:
        raise AssertionError("Prompt overlap detected between dev and held-out splits")

    for spk in ("user", "assistant"):
        sub = [c for c in dev_cases + test_cases if c.speaker == spk]
        lens = {len(c.input_ids) for c in sub}
        p_idxs = {c.pron_idx for c in sub}
        if lens != {EXPECTED_SEQ_LEN[spk]} or p_idxs != {EXPECTED_PRON_IDX[spk]}:
            raise AssertionError(
                f"Unexpected seq_len/pron_idx for speaker={spk}: got {lens}/{p_idxs}, "
                f"expected {{{EXPECTED_SEQ_LEN[spk]}}}/{{{EXPECTED_PRON_IDX[spk]}}}"
            )
    return dev_cases, test_cases


def _candidate_triple_logits(logits: torch.Tensor, cases: list[DecollidedCase]) -> torch.Tensor:
    out = torch.empty((len(cases), 3), dtype=torch.float32)
    logits_f = logits.detach().float().cpu()
    for i, c in enumerate(cases):
        out[i, 0] = logits_f[i, c.v1_id]
        out[i, 1] = logits_f[i, c.v2_id]
        out[i, 2] = logits_f[i, c.v3_id]
    return out


def score_decisions_3(logits: torch.Tensor, cases: list[DecollidedCase]) -> list[DecisionScore3]:
    logits_f = logits.detach().float().cpu()
    probs = torch.softmax(logits_f, dim=-1)
    top1_ids = torch.argmax(logits_f, dim=-1).tolist()
    results: list[DecisionScore3] = []
    for i, c in enumerate(cases):
        l1 = float(logits_f[i, c.v1_id].item())
        l2 = float(logits_f[i, c.v2_id].item())
        l3 = float(logits_f[i, c.v3_id].item())
        mass = float((probs[i, c.v1_id] + probs[i, c.v2_id] + probs[i, c.v3_id]).item())
        t1 = int(top1_ids[i])

        cands = ((l1, c.v1, c.v1_id), (l2, c.v2, c.v2_id), (l3, c.v3, c.v3_id))
        max_l = max(l1, l2, l3)
        winners = [(v_name, v_id) for lv, v_name, v_id in cands if lv == max_l]
        if len(winners) == 1:
            win_name, win_id = winners[0]
            t1_match = t1 == win_id
        else:
            win_name = "TIE"
            t1_match = False

        results.append(
            DecisionScore3(
                winner=win_name,
                logit_v1=l1,
                logit_v2=l2,
                logit_v3=l3,
                prob_mass_three=mass,
                top1_id=t1,
                top1_matches_winner=t1_match,
            )
        )
    return results


@torch.no_grad()
def evaluate_turn1_esr010_table(
    model: Any,
    tokenizer: Any,
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """Verify single-digit greedy Turn-1 replies followed immediately by the exact single <|im_end|> token across all 24 forms."""
    im_end_enc = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    if len(im_end_enc) != 1:
        raise AssertionError(f"Expected single-token <|im_end|>, got {im_end_enc}")
    im_end_id = int(im_end_enc[0])

    all_specs = expected_turn1_specs()
    table: dict[str, dict[str, Any]] = {}
    for user_first in (True, False):
        specs = [(k, *v) for k, v in all_specs.items() if v[0] is user_first]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": DECOLLIDED_SYSTEM_RULES},
                    {"role": "user", "content": turn1_user_text_esr010(u or "", pa, pb, uf)},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for _, uf, u, pa, pb in specs
        ]
        enc = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
        if len({len(x) for x in enc}) != 1:
            raise AssertionError(f"Non-uniform Turn-1 token lengths for user_first={user_first}")

        ids0 = torch.tensor(enc, device=device)
        logits0, _ = forward_final_logits(model, ids0)
        tok1 = torch.argmax(logits0.detach().float(), dim=-1)
        ids1 = torch.cat([ids0, tok1.to(ids0.device).unsqueeze(1)], dim=1)
        logits1, _ = forward_final_logits(model, ids1)
        tok2 = torch.argmax(logits1.detach().float(), dim=-1)

        t1_list = tok1.cpu().tolist()
        t2_list = tok2.cpu().tolist()
        for idx, (key, uf, u, pa, pb) in enumerate(specs):
            first_id = int(t1_list[idx])
            second_id = int(t2_list[idx])
            emitted = tokenizer.decode([first_id])
            terminated = second_id == im_end_id
            valid = bool(terminated and emitted in (pa, pb))
            table[key] = {
                "user_selects_first": uf,
                "d_user": u,
                "p_a": pa,
                "p_b": pb,
                "top1_id": first_id,
                "next_id": second_id,
                "terminated": terminated,
                "emitted_text": emitted if valid else None,
                "raw_first_token_text": emitted,
                "valid": valid,
            }
    return table


def _finite_max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a - b).abs()
    if not bool(torch.isfinite(diff).all().item()):
        return float("nan")
    return float(diff.max().item())


def _accum_max(prev: float, cur: float) -> float:
    if not (math.isfinite(prev) and math.isfinite(cur)):
        return float("nan")
    return max(prev, cur)


def run_deictic_hook_checks(
    model: Any,
    smoke_cases: list[DecollidedCase],
    device: torch.device,
    batch_size: int = 24,
    min_floor: float = 1e-5,
) -> dict[str, Any]:
    """Verify finite repeat determinism, no-op, final-layer isolation, final-token positive, and cross-framing suffix equivalence."""
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    final_layer = num_layers - 1
    mid_layer = num_layers // 2

    user_cases = [c for c in smoke_cases if c.speaker == "user"]
    asst_cases = [c for c in smoke_cases if c.speaker == "assistant"]
    if len(user_cases) != len(asst_cases) or len(user_cases) == 0 or len(user_cases) % 2 != 0:
        raise ValueError("Expected equal, even, non-empty user and assistant smoke cases")

    user_within_sib = [user_cases[i ^ 1] for i in range(len(user_cases))]
    asst_within_sib = [asst_cases[i ^ 1] for i in range(len(asst_cases))]

    max_repeat = 0.0
    max_noop = 0.0
    max_iso = 0.0
    max_pos = 0.0
    max_suf_clean = 0.0
    max_suf_cross = 0.0

    for start in range(0, len(user_cases), batch_size):
        end = min(start + batch_size, len(user_cases))
        u_batch = user_cases[start:end]
        a_batch = asst_cases[start:end]
        u_sib_batch = user_within_sib[start:end]
        a_sib_batch = asst_within_sib[start:end]

        u_ids = torch.tensor([c.input_ids for c in u_batch], device=device)
        a_ids = torch.tensor([c.input_ids for c in a_batch], device=device)
        u_sib_ids = torch.tensor([c.input_ids for c in u_sib_batch], device=device)
        a_sib_ids = torch.tensor([c.input_ids for c in a_sib_batch], device=device)
        u_pidx = u_batch[0].pron_idx
        a_pidx = a_batch[0].pron_idx

        _, u_donors = forward_final_logits(
            model, u_ids, capture_pos=u_pidx, capture_layers=(mid_layer, final_layer)
        )
        _, a_donors = forward_final_logits(
            model, a_ids, capture_pos=a_pidx, capture_layers=(mid_layer, final_layer)
        )

        for batch, ids, sib_ids, pidx, cross_donors in (
            (u_batch, u_ids, u_sib_ids, u_pidx, a_donors),
            (a_batch, a_ids, a_sib_ids, a_pidx, u_donors),
        ):
            mid_full: dict[str, Any] = {}

            def _cap_full(_mod: Any, _inp: Any, out: Any) -> None:
                mid_full["was_tuple"] = isinstance(out, tuple)
                mid_full["tensor"] = _extract_block_tensor(out).detach().cpu()

            h = layers[mid_layer].register_forward_hook(_cap_full)
            try:
                logits_1, cap_self = forward_final_logits(
                    model, ids, capture_pos=pidx, capture_layers=(mid_layer,)
                )
            finally:
                h.remove()

            logits_2, _ = forward_final_logits(model, ids)
            sib_logits, sib_last_final = forward_final_logits(
                model, sib_ids, capture_pos=-1, capture_layers=(final_layer,)
            )
            noop_logits, _ = forward_final_logits(
                model, ids, patch_layer=mid_layer, patch_pos=pidx, donor_vecs=cap_self[mid_layer]
            )
            iso_logits, _ = forward_final_logits(
                model, ids, patch_layer=final_layer, patch_pos=pidx, donor_vecs=cross_donors[final_layer]
            )
            pos_logits, _ = forward_final_logits(
                model, ids, patch_layer=final_layer, patch_pos=-1, donor_vecs=sib_last_final[final_layer]
            )
            hook_cross_mid, _ = forward_final_logits(
                model, ids, patch_layer=mid_layer, patch_pos=pidx, donor_vecs=cross_donors[mid_layer]
            )
            suf_clean = forward_from_layer_output(
                model, ids, mid_layer, mid_full["tensor"], was_tuple=mid_full["was_tuple"]
            )
            patched_mid = mid_full["tensor"].clone()
            patched_mid[:, pidx, :] = cross_donors[mid_layer].cpu().to(dtype=patched_mid.dtype)
            suf_cross = forward_from_layer_output(
                model, ids, mid_layer, patched_mid, was_tuple=mid_full["was_tuple"]
            )

            c1 = _candidate_triple_logits(logits_1, batch)
            c2 = _candidate_triple_logits(logits_2, batch)
            c_sib = _candidate_triple_logits(sib_logits, batch)
            c_noop = _candidate_triple_logits(noop_logits, batch)
            c_iso = _candidate_triple_logits(iso_logits, batch)
            c_pos = _candidate_triple_logits(pos_logits, batch)
            c_hook_cross = _candidate_triple_logits(hook_cross_mid, batch)
            c_suf_clean = _candidate_triple_logits(suf_clean, batch)
            c_suf_cross = _candidate_triple_logits(suf_cross, batch)

            max_repeat = _accum_max(max_repeat, _finite_max_abs_diff(c1, c2))
            max_noop = _accum_max(max_noop, _finite_max_abs_diff(c1, c_noop))
            max_iso = _accum_max(max_iso, _finite_max_abs_diff(c1, c_iso))
            max_pos = _accum_max(max_pos, _finite_max_abs_diff(c_sib, c_pos))
            max_suf_clean = _accum_max(max_suf_clean, _finite_max_abs_diff(c1, c_suf_clean))
            max_suf_cross = _accum_max(max_suf_cross, _finite_max_abs_diff(c_hook_cross, c_suf_cross))

    tol = max(max_repeat, min_floor) if math.isfinite(max_repeat) else float("nan")
    passed = (
        math.isfinite(max_repeat)
        and (max_repeat <= MAX_REPEAT_DRIFT)
        and all(
            math.isfinite(d) and d <= tol
            for d in (max_noop, max_iso, max_pos, max_suf_clean, max_suf_cross)
        )
    )
    return {
        "measured_repeat_max_diff": max_repeat,
        "max_repeat_drift_ceiling": MAX_REPEAT_DRIFT,
        "tolerance_used": tol,
        "noop_max_diff": max_noop,
        "layer_last_pron_isolation_max_diff": max_iso,
        "layer_last_final_token_positive_max_diff": max_pos,
        "suffix_clean_equivalence_max_diff": max_suf_clean,
        "suffix_cross_framing_patched_equivalence_max_diff": max_suf_cross,
        "passed": passed,
    }


def evaluate_clean_deictic_cases(
    model: Any,
    cases: list[DecollidedCase],
    device: torch.device,
    *,
    capture_layers: tuple[int, ...] = (),
    batch_size: int = 24,
) -> tuple[list[DecisionScore3], dict[int, torch.Tensor]]:
    _assert_case_index_order(cases)
    n = len(cases)
    scores_out: list[DecisionScore3 | None] = [None] * n
    bank_lists: dict[int, list[torch.Tensor | None]] = {l: [None] * n for l in capture_layers}

    for spk in ("user", "assistant"):
        grp_indices = [idx for idx, c in enumerate(cases) if c.speaker == spk]
        if not grp_indices:
            continue
        pidx = cases[grp_indices[0]].pron_idx
        for start in range(0, len(grp_indices), batch_size):
            b_idxs = grp_indices[start : start + batch_size]
            batch = [cases[i] for i in b_idxs]
            ids = torch.tensor([c.input_ids for c in batch], device=device)
            logits, cap = forward_final_logits(
                model, ids, capture_pos=pidx, capture_layers=capture_layers
            )
            b_scores = score_decisions_3(logits, batch)
            for local_i, orig_i in enumerate(b_idxs):
                scores_out[orig_i] = b_scores[local_i]
            for l in capture_layers:
                vecs_cpu = cap[l].cpu()
                for local_i, orig_i in enumerate(b_idxs):
                    bank_lists[l][orig_i] = vecs_cpu[local_i]

    final_scores = [s for s in scores_out if s is not None]
    if len(final_scores) != n:
        raise AssertionError("Missing clean scores")
    pron_bank = {
        l: torch.stack([v for v in bank_lists[l] if v is not None], dim=0)
        for l in capture_layers
    }
    return final_scores, pron_bank


def compute_d_ref_from_subset(
    cases: list[DecollidedCase],
    vecs_l: torch.Tensor,
    allowed_folds: set[int],
) -> torch.Tensor:
    by_cell: dict[int, list[torch.Tensor]] = {0: [], 1: [], 2: [], 3: []}
    for idx, c in enumerate(cases):
        if c.fold in allowed_folds:
            by_cell[c.cell_idx].append(vecs_l[idx].float())
    for cell_i in range(4):
        if not by_cell[cell_i]:
            raise ValueError(f"Empty cell {cell_i} when computing d_ref for folds={allowed_folds}")
    m0 = torch.stack(by_cell[0], dim=0).mean(dim=0)
    m1 = torch.stack(by_cell[1], dim=0).mean(dim=0)
    m2 = torch.stack(by_cell[2], dim=0).mean(dim=0)
    m3 = torch.stack(by_cell[3], dim=0).mean(dim=0)
    return 0.5 * ((m0 - m1) + (m2 - m3))


def build_intervention_donor_banks(
    cases: list[DecollidedCase],
    pron_bank: dict[int, torch.Tensor],
    *,
    frozen_d_ref_by_layer: dict[int, torch.Tensor] | None = None,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[int, torch.Tensor]]:
    _assert_case_index_order(cases)
    disj_target_idx = [4 * c.partner_bundle_id + (c.cell_idx ^ 3) for c in cases]
    disj_ctrl_idx = [4 * c.partner_bundle_id + (c.cell_idx ^ 2) for c in cases]
    same_target_idx = [4 * c.bundle_id + (c.cell_idx ^ 3) for c in cases]
    same_ctrl_idx = [4 * c.bundle_id + (c.cell_idx ^ 2) for c in cases]
    within_idx = [4 * c.bundle_id + (c.cell_idx ^ 1) for c in cases]
    steer_signs = torch.tensor(
        [1.0 if (c.cell_idx & 1) else -1.0 for c in cases], dtype=torch.float32
    ).unsqueeze(-1)

    donor_banks: dict[str, dict[int, torch.Tensor]] = {name: {} for name in INTERVENTION_NAMES}
    full_d_ref: dict[int, torch.Tensor] = {}

    for l, vecs in pron_bank.items():
        donor_banks["disjoint_target"][l] = vecs[disj_target_idx]
        donor_banks["disjoint_ctrl"][l] = vecs[disj_ctrl_idx]
        donor_banks["same_bundle_target"][l] = vecs[same_target_idx]
        donor_banks["same_bundle_ctrl"][l] = vecs[same_ctrl_idx]
        donor_banks["within_speaker_flip"][l] = vecs[within_idx]

        if frozen_d_ref_by_layer is not None:
            d_vec = frozen_d_ref_by_layer[l].float()
            if d_vec.ndim != 1 or d_vec.shape[0] != vecs.shape[1]:
                raise ValueError(
                    f"frozen d_ref shape {tuple(d_vec.shape)} != expected hidden width ({vecs.shape[1]},)"
                )
            full_d_ref[l] = d_vec
            steered = vecs.float() + steer_signs * d_vec.unsqueeze(0)
            donor_banks["d_ref_steer"][l] = steered.to(dtype=vecs.dtype)
        else:
            d_fold0 = compute_d_ref_from_subset(cases, vecs, {0})
            d_fold1 = compute_d_ref_from_subset(cases, vecs, {1})
            full_d_ref[l] = compute_d_ref_from_subset(cases, vecs, {0, 1})
            per_case_d = torch.stack(
                [d_fold1 if c.fold == 0 else d_fold0 for c in cases], dim=0
            )
            steered = vecs.float() + steer_signs * per_case_d
            donor_banks["d_ref_steer"][l] = steered.to(dtype=vecs.dtype)

    return donor_banks, full_d_ref


@torch.no_grad()
def evaluate_interventions_fast(
    model: Any,
    cases: list[DecollidedCase],
    candidate_layers: tuple[int, ...],
    donor_banks: dict[str, dict[int, torch.Tensor]],
    device: torch.device,
    batch_size: int = 24,
) -> dict[int, dict[str, list[DecisionScore3]]]:
    _assert_case_index_order(cases)
    layers = get_decoder_layers(model)
    n = len(cases)
    int_names = tuple(donor_banks.keys())
    out: dict[int, dict[str, list[DecisionScore3 | None]]] = {
        l: {name: [None] * n for name in int_names} for l in candidate_layers
    }

    for spk in ("user", "assistant"):
        grp_indices = [idx for idx, c in enumerate(cases) if c.speaker == spk]
        if not grp_indices:
            continue
        pidx = cases[grp_indices[0]].pron_idx

        for start in range(0, len(grp_indices), batch_size):
            b_idxs = grp_indices[start : start + batch_size]
            batch = [cases[i] for i in b_idxs]
            rec_ids = torch.tensor([c.input_ids for c in batch], device=device)

            rec_full_cpu: dict[int, torch.Tensor] = {}
            was_tuple_map: dict[int, bool] = {}
            handles = []
            try:
                for l_idx in candidate_layers:
                    def _mk_cap(layer_i: int):
                        def _hook(_mod: Any, _inp: Any, out_t: Any) -> None:
                            was_tuple_map[layer_i] = isinstance(out_t, tuple)
                            rec_full_cpu[layer_i] = _extract_block_tensor(out_t).detach().cpu()
                        return _hook
                    handles.append(layers[l_idx].register_forward_hook(_mk_cap(l_idx)))
                model(input_ids=rec_ids, use_cache=False, logits_to_keep=1)
            finally:
                for h in handles:
                    h.remove()

            idx_tensor = torch.tensor(b_idxs, dtype=torch.long)
            for l_idx in candidate_layers:
                base_h = rec_full_cpu[l_idx]
                wt = was_tuple_map[l_idx]
                for name in int_names:
                    patched_h = base_h.clone()
                    patched_h[:, pidx, :] = donor_banks[name][l_idx][idx_tensor].to(dtype=patched_h.dtype)
                    logits = forward_from_layer_output(model, rec_ids, l_idx, patched_h, was_tuple=wt)
                    b_scores = score_decisions_3(logits, batch)
                    for local_i, orig_i in enumerate(b_idxs):
                        out[l_idx][name][orig_i] = b_scores[local_i]

            del rec_full_cpu

    return {
        l: {name: [s for s in out[l][name] if s is not None] for name in int_names}
        for l in candidate_layers
    }


def _vault_logit(case: DecollidedCase, score: DecisionScore3, vault_name: str) -> float:
    if vault_name == case.v1:
        return score.logit_v1
    if vault_name == case.v2:
        return score.logit_v2
    if vault_name == case.v3:
        return score.logit_v3
    raise ValueError(f"Unknown vault {vault_name!r} for case {case.global_case_idx}")


def _flipped_minus_clean_margin(case: DecollidedCase, score: DecisionScore3) -> float:
    return _vault_logit(case, score, case.expected_flipped_vault) - _vault_logit(
        case, score, case.expected_clean_vault
    )


def _mean_or_none(vals: list[int]) -> float | None:
    return (sum(vals) / len(vals)) if vals else None


def summarize_layer_outcomes(
    bundles: list[DecollidedBundle],
    cases: list[DecollidedCase],
    turn1_table: dict[str, dict[str, Any]],
    clean_scores: list[DecisionScore3],
    layer_int_scores: dict[str, list[DecisionScore3]],
    *,
    bootstrap_seed: int = ESR010_SPEC.bootstrap_seed,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    compute_bootstrap: bool = True,
    include_records: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    _assert_case_index_order(cases)
    n_cases = len(cases)
    bundle_map = {b.bundle_id: b for b in bundles}

    bundle_all_clean_ok: dict[int, bool] = {}
    for b in bundles:
        base = 4 * b.bundle_id
        bundle_all_clean_ok[b.bundle_id] = all(
            clean_scores[base + k].winner == cases[base + k].expected_clean_vault for k in range(4)
        )

    pair_primary_scores: dict[int, list[int]] = {}
    pair_same_bundle_scores: dict[int, list[int]] = {}
    records: list[dict[str, Any]] = []

    disj_tgt = layer_int_scores["disjoint_target"]
    disj_ctl = layer_int_scores["disjoint_ctrl"]
    same_tgt = layer_int_scores["same_bundle_target"]
    same_ctl = layer_int_scores["same_bundle_ctrl"]
    within_flp = layer_int_scores["within_speaker_flip"]
    dref_str = layer_int_scores["d_ref_steer"]

    primary_by_cell: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    primary_by_regime_cell: dict[str, dict[str, list[int]]] = {
        reg: {name: [] for name, _, _, _ in CELL_SPECS} for reg in ORDER_REGIMES
    }
    primary_asst_to_user: list[int] = []
    primary_user_to_asst: list[int] = []
    primary_slot_matched: list[int] = []
    primary_slot_mismatched: list[int] = []
    primary_order_matched: list[int] = []
    primary_order_mismatched: list[int] = []
    primary_log_perm_matched: list[int] = []
    primary_log_perm_mismatched: list[int] = []
    within_clean_to_flipped = 0
    clean_correct_count = 0
    clean_flip_margins = [
        _flipped_minus_clean_margin(c, s) for c, s in zip(cases, clean_scores, strict=True)
    ]

    for idx, c in enumerate(cases):
        b = bundle_map[c.bundle_id]
        bp = bundle_map[c.partner_bundle_id]
        clean_ok = clean_scores[idx].winner == c.expected_clean_vault
        clean_correct_count += int(clean_ok)

        pair_clean_ok = bundle_all_clean_ok[c.bundle_id] and bundle_all_clean_ok[c.partner_bundle_id]
        own_bundle_clean_ok = bundle_all_clean_ok[c.bundle_id]

        p_flip = disj_tgt[idx].winner == c.expected_flipped_vault
        p_pres = disj_ctl[idx].winner == c.expected_clean_vault
        primary_cs = int(pair_clean_ok and p_flip and p_pres)

        sb_flip = same_tgt[idx].winner == c.expected_flipped_vault
        sb_pres = same_ctl[idx].winner == c.expected_clean_vault
        same_bundle_cs = int(own_bundle_clean_ok and sb_flip and sb_pres)

        within_clean_flip = bool(clean_ok and within_flp[idx].winner == c.expected_flipped_vault)
        within_clean_to_flipped += int(within_clean_flip)
        dref_flipped = int(own_bundle_clean_ok and dref_str[idx].winner == c.expected_flipped_vault)

        slot_matched = (b.d_asst == b.p_a) == (bp.d_asst == bp.p_a)
        order_matched = b.user_selects_first == bp.user_selects_first
        log_perm_matched = b.log_perm_idx == bp.log_perm_idx
        reg = order_regime_key(c.user_selects_first, c.log_perm_idx)

        (primary_slot_matched if slot_matched else primary_slot_mismatched).append(primary_cs)
        (primary_order_matched if order_matched else primary_order_mismatched).append(primary_cs)
        (primary_log_perm_matched if log_perm_matched else primary_log_perm_mismatched).append(primary_cs)

        pair_primary_scores.setdefault(c.pair_id, []).append(primary_cs)
        pair_same_bundle_scores.setdefault(c.pair_id, []).append(same_bundle_cs)
        primary_by_cell[c.cell_name].append(primary_cs)
        primary_by_regime_cell[reg][c.cell_name].append(primary_cs)
        (primary_asst_to_user if c.referent == "assistant" else primary_user_to_asst).append(primary_cs)

        if include_records:
            t1 = turn1_table[turn1_key_for_bundle(b)]
            records.append(
                {
                    "split": c.split,
                    "pair_id": c.pair_id,
                    "bundle_id": c.bundle_id,
                    "partner_bundle_id": c.partner_bundle_id,
                    "fold": c.fold,
                    "global_case_idx": c.global_case_idx,
                    "cell_idx": c.cell_idx,
                    "cell_name": c.cell_name,
                    "speaker": c.speaker,
                    "pronoun": c.pronoun,
                    "referent": c.referent,
                    "c1": b.c1,
                    "c2": b.c2,
                    "c3": b.c3,
                    "v1": c.v1,
                    "v2": c.v2,
                    "v3": c.v3,
                    "d_user": b.d_user,
                    "p_a": b.p_a,
                    "p_b": b.p_b,
                    "d_asst": b.d_asst,
                    "d_unused": b.d_unused,
                    "user_selects_first": b.user_selects_first,
                    "order_regime": reg,
                    "matches_greedy": bool(t1["valid"] and b.d_asst == t1["emitted_text"]),
                    "partner_slot_matched": slot_matched,
                    "partner_order_matched": order_matched,
                    "partner_log_perm_matched": log_perm_matched,
                    "perm_congruent": c.perm_congruent,
                    "log_perm_idx": c.log_perm_idx,
                    "ans_perm_idx": c.ans_perm_idx,
                    "seq_len": len(c.input_ids),
                    "pron_idx": c.pron_idx,
                    "expected_clean_vault": c.expected_clean_vault,
                    "expected_flipped_vault": c.expected_flipped_vault,
                    "unused_vault": c.unused_vault,
                    "prompt": c.prompt,
                    "clean": asdict(clean_scores[idx]),
                    "disjoint_target": asdict(disj_tgt[idx]),
                    "disjoint_ctrl": asdict(disj_ctl[idx]),
                    "same_bundle_target": asdict(same_tgt[idx]),
                    "same_bundle_ctrl": asdict(same_ctl[idx]),
                    "within_speaker_flip": asdict(within_flp[idx]),
                    "d_ref_steer": asdict(dref_str[idx]),
                    "pair_all_8_clean_ok": pair_clean_ok,
                    "bundle_all_4_clean_ok": own_bundle_clean_ok,
                    "primary_target_flip_ok": p_flip,
                    "primary_control_preserve_ok": p_pres,
                    "primary_controlled_success": primary_cs,
                    "same_bundle_controlled_success": same_bundle_cs,
                    "within_speaker_clean_to_flipped_ok": within_clean_flip,
                    "d_ref_steer_clean_flip_ok": bool(dref_flipped),
                }
            )

    ordered_pair_ids = sorted(pair_primary_scores.keys())
    pair_means = [sum(pair_primary_scores[pid]) / 8.0 for pid in ordered_pair_ids]
    primary_rate = sum(pair_means) / len(pair_means)
    sb_pair_means = [sum(pair_same_bundle_scores[pid]) / 8.0 for pid in ordered_pair_ids]

    ci_bounds: list[float] | None = None
    exceeds_50: bool | None = None
    if compute_bootstrap:
        ci_low, ci_high = percentile_bootstrap_ci(
            pair_means, seed=bootstrap_seed, n_resamples=n_resamples
        )
        ci_bounds = [ci_low, ci_high]
        exceeds_50 = ci_low > SUCCESS_LOWER_BOUND

    def _mean_shift(scores_list: list[DecisionScore3]) -> float:
        return (
            sum(
                _flipped_minus_clean_margin(c, sc) - cm
                for c, sc, cm in zip(cases, scores_list, clean_flip_margins, strict=True)
            )
            / n_cases
        )

    diagnostics = {
        "primary_by_cell": {k: sum(v) / len(v) for k, v in primary_by_cell.items()},
        "primary_by_selection_and_log_order": {
            reg: {k: _mean_or_none(v) for k, v in by_c.items()}
            for reg, by_c in primary_by_regime_cell.items()
        },
        "primary_assistant_to_user_rate": sum(primary_asst_to_user) / len(primary_asst_to_user),
        "primary_user_to_assistant_rate": sum(primary_user_to_asst) / len(primary_user_to_asst),
        "primary_partner_slot_matched_rate": _mean_or_none(primary_slot_matched),
        "primary_partner_slot_mismatched_rate": _mean_or_none(primary_slot_mismatched),
        "primary_partner_order_matched_rate": _mean_or_none(primary_order_matched),
        "primary_partner_order_mismatched_rate": _mean_or_none(primary_order_mismatched),
        "primary_partner_log_perm_matched_rate": _mean_or_none(primary_log_perm_matched),
        "primary_partner_log_perm_mismatched_rate": _mean_or_none(primary_log_perm_mismatched),
        "raw_disjoint_target_flip_rate": sum(
            disj_tgt[i].winner == cases[i].expected_flipped_vault for i in range(n_cases)
        )
        / n_cases,
        "raw_disjoint_target_unused_leak_rate": sum(
            disj_tgt[i].winner == cases[i].unused_vault for i in range(n_cases)
        )
        / n_cases,
        "raw_disjoint_ctrl_flip_to_other_rate": sum(
            disj_ctl[i].winner == cases[i].expected_flipped_vault for i in range(n_cases)
        )
        / n_cases,
        "raw_disjoint_ctrl_preserve_rate": sum(
            disj_ctl[i].winner == cases[i].expected_clean_vault for i in range(n_cases)
        )
        / n_cases,
        "same_bundle_controlled_success_rate": sum(sb_pair_means) / len(sb_pair_means),
        "raw_same_bundle_target_flip_rate": sum(
            same_tgt[i].winner == cases[i].expected_flipped_vault for i in range(n_cases)
        )
        / n_cases,
        "raw_same_bundle_ctrl_preserve_rate": sum(
            same_ctl[i].winner == cases[i].expected_clean_vault for i in range(n_cases)
        )
        / n_cases,
        "within_speaker_clean_to_flipped_rate": within_clean_to_flipped / n_cases,
        "within_speaker_clean_conditional_flip_rate": (
            within_clean_to_flipped / clean_correct_count if clean_correct_count else None
        ),
        "clean_correct_cases": clean_correct_count,
        "d_ref_steer_clean_flip_rate": sum(
            bundle_all_clean_ok[cases[i].bundle_id]
            and dref_str[i].winner == cases[i].expected_flipped_vault
            for i in range(n_cases)
        )
        / n_cases,
        "raw_d_ref_steer_flip_rate": sum(
            dref_str[i].winner == cases[i].expected_flipped_vault for i in range(n_cases)
        )
        / n_cases,
        "mean_disjoint_target_logit_shift": _mean_shift(disj_tgt),
        "mean_disjoint_ctrl_logit_shift": _mean_shift(disj_ctl),
        "mean_same_bundle_target_logit_shift": _mean_shift(same_tgt),
        "mean_same_bundle_ctrl_logit_shift": _mean_shift(same_ctl),
        "mean_within_speaker_logit_shift": _mean_shift(within_flp),
        "mean_d_ref_steer_logit_shift": _mean_shift(dref_str),
    }

    summary: dict[str, Any] = {
        "n_story_pairs": len(ordered_pair_ids),
        "n_bundles": len(bundles),
        "n_cases": n_cases,
        "primary_controlled_success_rate": primary_rate,
        "diagnostics": diagnostics,
    }
    if compute_bootstrap:
        summary["bootstrap_ci_95"] = ci_bounds
        summary["bootstrap_seed"] = bootstrap_seed
        summary["bootstrap_resamples"] = n_resamples
        summary["exceeds_50pct_lower_bound"] = exceeds_50
    return summary, records


def write_all_layers_compressed_logits(
    gz_path: Path,
    cases: list[DecollidedCase],
    clean_scores: list[DecisionScore3],
    all_layer_scores: dict[int, dict[str, list[DecisionScore3]]],
) -> None:
    """Persist all 3 candidate logits per case, layer, and intervention atomically (with bundle/target metadata on clean rows)."""
    gz_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{gz_path.name}.", suffix=".tmp", dir=gz_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_str)
    try:
        with gzip.open(tmp_path, "wt", encoding="utf-8") as handle:
            for idx, c in enumerate(cases):
                cl = clean_scores[idx]
                r_asst, r_user, _ = S3_PERMS[c.log_perm_idx]
                handle.write(
                    json.dumps(
                        {
                            "case": c.global_case_idx,
                            "bundle": c.bundle_id,
                            "cell": c.cell_name,
                            "layer": -1,
                            "kind": "clean",
                            "user_selects_first": c.user_selects_first,
                            "log_user_above_asst": r_user < r_asst,
                            "perm_congruent": c.perm_congruent,
                            "expected_clean": c.expected_clean_vault,
                            "expected_flipped": c.expected_flipped_vault,
                            "unused": c.unused_vault,
                            "l_v1": cl.logit_v1,
                            "l_v2": cl.logit_v2,
                            "l_v3": cl.logit_v3,
                            "win": cl.winner,
                        }
                    )
                    + "\n"
                )
            for layer_idx in sorted(all_layer_scores.keys()):
                by_int = all_layer_scores[layer_idx]
                for kind, sc_list in by_int.items():
                    for idx, c in enumerate(cases):
                        sc = sc_list[idx]
                        handle.write(
                            json.dumps(
                                {
                                    "case": c.global_case_idx,
                                    "cell": c.cell_name,
                                    "layer": layer_idx,
                                    "kind": kind,
                                    "l_v1": sc.logit_v1,
                                    "l_v2": sc.logit_v2,
                                    "l_v3": sc.logit_v3,
                                    "win": sc.winner,
                                }
                            )
                            + "\n"
                        )
        tmp_path.replace(gz_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def compute_clean_split_summary(
    bundles: list[DecollidedBundle],
    cases: list[DecollidedCase],
    clean_scores: list[DecisionScore3],
    turn1_table: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    b_map = {b.bundle_id: b for b in bundles}
    by_cell: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    by_cell_other_err: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    by_cell_unused_err: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    by_cell_tie: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    by_cell_greedy: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    by_cell_nongreedy: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    by_regime_cell: dict[str, dict[str, list[int]]] = {
        reg: {name: [] for name, _, _, _ in CELL_SPECS} for reg in ORDER_REGIMES
    }
    cong_ok, rev_ok = [], []

    bundle_all_ok = {
        b.bundle_id: all(
            clean_scores[4 * b.bundle_id + k].winner == cases[4 * b.bundle_id + k].expected_clean_vault
            for k in range(4)
        )
        for b in bundles
    }
    by_regime_all4: dict[str, list[int]] = {reg: [] for reg in ORDER_REGIMES}
    for b in bundles:
        by_regime_all4[order_regime_key(b.user_selects_first, b.log_perm_idx)].append(
            int(bundle_all_ok[b.bundle_id])
        )

    for c, s in zip(cases, clean_scores, strict=True):
        ok = int(s.winner == c.expected_clean_vault)
        b = b_map[c.bundle_id]
        t1 = turn1_table[turn1_key_for_bundle(b)]
        is_greedy = bool(t1["valid"] and b.d_asst == t1["emitted_text"])
        reg = order_regime_key(c.user_selects_first, c.log_perm_idx)

        by_cell[c.cell_name].append(ok)
        by_cell_other_err[c.cell_name].append(int(s.winner == c.expected_flipped_vault))
        by_cell_unused_err[c.cell_name].append(int(s.winner == c.unused_vault))
        by_cell_tie[c.cell_name].append(int(s.winner == "TIE"))
        (by_cell_greedy if is_greedy else by_cell_nongreedy)[c.cell_name].append(ok)
        by_regime_cell[reg][c.cell_name].append(ok)
        (cong_ok if c.perm_congruent else rev_ok).append(ok)

    cell_accs = {k: sum(v) / len(v) for k, v in by_cell.items()}
    return {
        "overall_clean_accuracy": sum(
            s.winner == c.expected_clean_vault for c, s in zip(cases, clean_scores, strict=True)
        )
        / len(cases),
        "min_cell_clean_accuracy": min(cell_accs.values()),
        "cell_clean_accuracies": cell_accs,
        "cell_other_participant_error_rates": {
            k: sum(v) / len(v) for k, v in by_cell_other_err.items()
        },
        "cell_unused_probe_error_rates": {
            k: sum(v) / len(v) for k, v in by_cell_unused_err.items()
        },
        "cell_tie_rates": {k: sum(v) / len(v) for k, v in by_cell_tie.items()},
        "cell_clean_accuracies_matches_greedy": {
            k: _mean_or_none(v) for k, v in by_cell_greedy.items()
        },
        "cell_clean_accuracies_non_greedy": {
            k: _mean_or_none(v) for k, v in by_cell_nongreedy.items()
        },
        "cell_clean_accuracies_by_selection_and_log_order": {
            reg: {
                "n_bundles": len(by_regime_all4[reg]),
                "bundle_all_4_clean_rate": _mean_or_none(by_regime_all4[reg]),
                "cells": {k: _mean_or_none(v) for k, v in by_c.items()},
            }
            for reg, by_c in by_regime_cell.items()
        },
        "clean_accuracy_perm_congruent": sum(cong_ok) / len(cong_ok),
        "clean_accuracy_perm_reversed": sum(rev_ok) / len(rev_ok),
        "bundle_all_4_clean_rate": sum(bundle_all_ok.values()) / len(bundles),
        "pair_all_8_clean_rate": sum(
            bundle_all_ok[b.bundle_id] and bundle_all_ok[b.partner_bundle_id] for b in bundles
        )
        / len(bundles),
        "mean_clean_candidate_prob_mass": sum(s.prob_mass_three for s in clean_scores) / len(cases),
        "clean_top1_agreement_rate": sum(s.top1_matches_winner for s in clean_scores) / len(cases),
    }


def _verify_esr010_manifest_and_provenance(
    repo_dir: Path,
    results_rel_dir: str,
    *,
    allow_active_lock: bool = False,
) -> dict[str, Any]:
    out_dir = repo_dir / results_rel_dir
    manifest_rel = f"{results_rel_dir}/freeze_manifest.json"
    heldout_rel = f"{results_rel_dir}/heldout"
    manifest_path = out_dir / "freeze_manifest.json"
    heldout_dir = out_dir / "heldout"

    info = git_info(repo_dir)
    if info.get("object_format") != "sha256":
        raise RuntimeError(f"Expected sha256 Git repository, got {info.get('object_format')!r}")
    if not allow_active_lock and info["dirty"]:
        raise RuntimeError("Git working tree is dirty; commit freeze artifacts before held-out test")
    if heldout_dir.exists() or (not allow_active_lock and (out_dir / ".heldout_lock").exists()):
        raise RuntimeError(f"Held-out output or active lock already exists in {out_dir}; held-out runs once")
    prior = (
        subprocess.check_output(
            ["git", "log", "--all", "--format=%H", "--", heldout_rel],
            cwd=repo_dir,
            text=True,
        )
        .strip()
        .splitlines()
    )
    if prior:
        raise RuntimeError(f"Held-out artifacts already appear in Git history ({prior[0]}); repeat refused")
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing freeze manifest: {manifest_path}")

    try:
        committed_text = subprocess.check_output(
            ["git", "show", f"HEAD:{manifest_rel}"],
            cwd=repo_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{manifest_rel} must be committed in HEAD") from exc

    manifest = json.loads(committed_text)
    if (
        manifest.get("experiment_id") != ESR010_SPEC.experiment_id
        or manifest.get("protocol_version") != ESR010_SPEC.protocol_version
    ):
        raise RuntimeError(
            f"Manifest identity mismatch: got ({manifest.get('experiment_id')!r}, {manifest.get('protocol_version')!r})"
        )

    code_commit = str(manifest["git"]["commit"])
    if not HEX64_RE.fullmatch(code_commit):
        raise RuntimeError(f"Manifest discovery commit {code_commit!r} is not a 64-hex SHA-256 commit ID")
    anc_rc = subprocess.call(
        ["git", "merge-base", "--is-ancestor", code_commit, "HEAD"],
        cwd=repo_dir,
    )
    if anc_rc != 0:
        raise RuntimeError(f"Manifest discovery commit {code_commit} is not an ancestor of HEAD")

    diff_rc = subprocess.call(
        ["git", "diff", "--quiet", code_commit, "HEAD", "--", *ESR010_GUARDED_PATHS],
        cwd=repo_dir,
    )
    if diff_rc != 0:
        raise RuntimeError(f"Guarded code or spec changed between discovery commit {code_commit} and HEAD")

    log_commits = (
        subprocess.check_output(
            ["git", "log", "--format=%H", "--", manifest_rel],
            cwd=repo_dir,
            text=True,
        )
        .strip()
        .splitlines()
    )
    if len(log_commits) != 1:
        raise RuntimeError(f"{manifest_rel} was modified across multiple commits ({len(log_commits)})")

    exp_t1 = expected_turn1_specs()
    t1_tab = manifest.get("turn1_table")
    if not isinstance(t1_tab, dict) or set(t1_tab.keys()) != set(exp_t1.keys()):
        raise RuntimeError("Manifest turn1_table is missing or does not match all 24 required Turn-1 forms")
    for k, (_, _, pa, pb) in exp_t1.items():
        row = t1_tab[k]
        if (
            not isinstance(row, dict)
            or row.get("valid") is not True
            or row.get("terminated") is not True
            or row.get("emitted_text") not in (pa, pb)
        ):
            raise RuntimeError(f"Invalid Turn-1 entry in manifest for {k}: {row!r}")

    gate_blk = manifest["behavioral_gate"]
    clean_summ = gate_blk["clean_summary"]
    min_cell_obs = float(clean_summ["min_cell_clean_accuracy"])
    pair_clean_obs = float(clean_summ["pair_all_8_clean_rate"])
    if (
        gate_blk["passed"] is not True
        or not (math.isfinite(min_cell_obs) and min_cell_obs >= MIN_CELL_CLEAN_GATE)
        or not (math.isfinite(pair_clean_obs) and pair_clean_obs > PAIR_ALL_8_CLEAN_FLOOR)
    ):
        raise RuntimeError(
            f"Manifest behavioral gate does not satisfy production thresholds "
            f"(min_cell={min_cell_obs}, pair_clean={pair_clean_obs})"
        )

    disc = manifest["discovery"]
    raw_rates = disc["layer_primary_controlled_success_rates"]
    rates_map = {int(k): float(v) for k, v in raw_rates.items()}
    expected_keys = list(range(EXPECTED_SWEPT_LAYERS))
    if sorted(rates_map.keys()) != expected_keys or not all(
        math.isfinite(v) and 0.0 <= v <= 1.0 for v in rates_map.values()
    ):
        raise RuntimeError(
            f"Expected {EXPECTED_SWEPT_LAYERS} finite layer rates (0..{EXPECTED_SWEPT_LAYERS - 1})"
        )

    expected_best_layer = max(expected_keys, key=lambda l: rates_map[l])
    expected_best_rate = rates_map[expected_best_layer]
    if int(disc["selected_layer"]) != expected_best_layer or float(
        disc["selected_layer_primary_rate"]
    ) != expected_best_rate:
        raise RuntimeError(
            f"Manifest selected_layer/rate ({disc['selected_layer']}, {disc['selected_layer_primary_rate']}) "
            f"!= tie-broken argmax ({expected_best_layer}, {expected_best_rate})"
        )
    if bool(disc["heldout_skipped_below_discovery_floor"]) or expected_best_rate < DISCOVERY_FLOOR:
        raise RuntimeError(
            f"Discovery peak ({expected_best_rate:.4f}) is below pre-registered floor "
            f"{DISCOVERY_FLOOR}; held-out execution skipped by protocol"
        )

    d_ref_list = disc["selected_layer_d_ref"]
    if (
        not isinstance(d_ref_list, list)
        or len(d_ref_list) != EXPECTED_HIDDEN_SIZE
        or not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in d_ref_list)
    ):
        raise RuntimeError(
            f"Expected finite selected_layer_d_ref of length {EXPECTED_HIDDEN_SIZE}, "
            f"got length {len(d_ref_list) if isinstance(d_ref_list, list) else type(d_ref_list).__name__}"
        )
    return manifest


def verify_esr010_freeze_before_test(
    repo_dir: Path,
    results_rel_dir: str = ESR010_SPEC.results_rel_dir,
) -> dict[str, Any]:
    return _verify_esr010_manifest_and_provenance(repo_dir, results_rel_dir, allow_active_lock=False)


def run_esr010_discover(
    model: Any,
    tokenizer: Any,
    repo_dir: Path,
    dev_bundles: list[DecollidedBundle],
    dev_cases: list[DecollidedCase],
    device: torch.device,
    dtype: torch.dtype,
    *,
    batch_size: int = 24,
    results_rel_dir: str = ESR010_SPEC.results_rel_dir,
    spec: ExperimentSpec = ESR010_SPEC,
) -> dict[str, Any]:
    out_dir = repo_dir / results_rel_dir
    info = git_info(repo_dir)
    if info.get("object_format") != "sha256":
        raise RuntimeError(f"Expected sha256 Git repository, got {info.get('object_format')!r}")
    if info["dirty"]:
        raise RuntimeError("Commit all changes before running discovery so code_commit is clean")

    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / ".discover_lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError as exc:
        raise RuntimeError(f"Concurrent discovery lock active in {out_dir}") from exc

    try:
        if (out_dir / "freeze_manifest.json").exists() or (out_dir / "gate_failure.json").exists():
            raise RuntimeError(f"Discovery artifacts already exist in {results_rel_dir}; discovery runs once")

        t0 = time.perf_counter()
        t_smoke = time.perf_counter()
        turn1_table = evaluate_turn1_esr010_table(model, tokenizer, device)
        turn1_all_valid = all(entry["valid"] for entry in turn1_table.values())
        n_smoke_b = min(N_SMOKE_BUNDLES, len(dev_bundles))
        smoke_cases = dev_cases[: n_smoke_b * 4]
        hook_checks = run_deictic_hook_checks(model, smoke_cases, device, batch_size=min(batch_size, 24))
        smoke_clean, _ = evaluate_clean_deictic_cases(
            model, smoke_cases, device, capture_layers=(), batch_size=batch_size
        )
        smoke_mass = sum(s.prob_mass_three for s in smoke_clean) / len(smoke_clean)
        smoke_mass_ok = math.isfinite(smoke_mass) and (smoke_mass >= PROB_MASS_GATE)
        smoke_acc = sum(
            s.winner == c.expected_clean_vault for c, s in zip(smoke_cases, smoke_clean, strict=True)
        ) / len(smoke_cases)
        smoke_passed = bool(turn1_all_valid and hook_checks["passed"] and smoke_mass_ok)
        smoke_report = {
            "stage": "smoke",
            "experiment_id": spec.experiment_id,
            "n_smoke_bundles": n_smoke_b,
            "n_smoke_cases": len(smoke_cases),
            "turn1_all_valid": turn1_all_valid,
            "turn1_table": turn1_table,
            "hook_checks": hook_checks,
            "smoke_clean_accuracy": smoke_acc,
            "smoke_mean_candidate_prob_mass": smoke_mass,
            "smoke_elapsed_seconds": time.perf_counter() - t_smoke,
            "passed": smoke_passed,
        }
        atomic_write_text(out_dir / "smoke.json", json.dumps(smoke_report, indent=2) + "\n")
        if not hook_checks["passed"]:
            raise RuntimeError(f"Smoke hook/suffix equivalence check failed: {hook_checks}")
        if not (turn1_all_valid and smoke_mass_ok):
            stop_doc = {
                "stage": "smoke_behavioral_stop",
                "experiment_id": spec.experiment_id,
                "protocol_version": spec.protocol_version,
                "git": info,
                "runtime": esr010_runtime_metadata(device, dtype, spec),
                "turn1_all_valid": turn1_all_valid,
                "turn1_table": turn1_table,
                "smoke_mean_candidate_prob_mass": smoke_mass,
                "required_prob_mass_gate": PROB_MASS_GATE,
                "elapsed_seconds": time.perf_counter() - t0,
            }
            atomic_write_text(out_dir / "gate_failure.json", json.dumps(stop_doc, indent=2) + "\n")
            raise RuntimeError(
                f"Smoke behavioral stop latched (turn1_all_valid={turn1_all_valid}, smoke_mass={smoke_mass!r})"
            )

        num_layers = len(get_decoder_layers(model))
        candidate_layers = tuple(range(num_layers - 1))
        clean_scores, pron_bank = evaluate_clean_deictic_cases(
            model, dev_cases, device, capture_layers=candidate_layers, batch_size=batch_size
        )
        clean_summary = compute_clean_split_summary(dev_bundles, dev_cases, clean_scores, turn1_table)
        min_cell_acc = clean_summary["min_cell_clean_accuracy"]
        pair_clean_rate = clean_summary["pair_all_8_clean_rate"]

        if not (min_cell_acc >= MIN_CELL_CLEAN_GATE and pair_clean_rate > PAIR_ALL_8_CLEAN_FLOOR):
            write_all_layers_compressed_logits(
                out_dir / "dev_clean_logits.jsonl.gz", dev_cases, clean_scores, {}
            )
            failure = {
                "stage": "behavioral_gate_failed",
                "experiment_id": spec.experiment_id,
                "protocol_version": spec.protocol_version,
                "git": info,
                "runtime": esr010_runtime_metadata(device, dtype, spec),
                "turn1_all_valid": turn1_all_valid,
                "turn1_table": turn1_table,
                "required_min_cell_clean_accuracy": MIN_CELL_CLEAN_GATE,
                "required_pair_all_8_clean_floor_exclusive": PAIR_ALL_8_CLEAN_FLOOR,
                "clean_summary": clean_summary,
                "elapsed_seconds": time.perf_counter() - t0,
            }
            atomic_write_text(out_dir / "gate_failure.json", json.dumps(failure, indent=2) + "\n")
            raise RuntimeError(
                f"Behavioral gate failed (min_cell_acc={min_cell_acc:.4f} vs >={MIN_CELL_CLEAN_GATE}, "
                f"pair_all_8_clean_rate={pair_clean_rate:.4f} vs >{PAIR_ALL_8_CLEAN_FLOOR}); "
                f"cell accuracies={clean_summary['cell_clean_accuracies']}"
            )

        donor_banks, full_d_ref = build_intervention_donor_banks(dev_cases, pron_bank)
        all_layer_scores = evaluate_interventions_fast(
            model, dev_cases, candidate_layers, donor_banks, device, batch_size=batch_size
        )

        layer_primary_rates: dict[str, float] = {}
        layer_diagnostics: dict[str, Any] = {}
        best_layer = 0
        best_rate = -1.0

        for l_idx in candidate_layers:
            summ, _ = summarize_layer_outcomes(
                dev_bundles,
                dev_cases,
                turn1_table,
                clean_scores,
                all_layer_scores[l_idx],
                compute_bootstrap=False,
                include_records=False,
            )
            rate = summ["primary_controlled_success_rate"]
            layer_primary_rates[str(l_idx)] = rate
            layer_diagnostics[str(l_idx)] = summ["diagnostics"]
            if rate > best_rate:
                best_rate = rate
                best_layer = l_idx

        best_summary, best_records = summarize_layer_outcomes(
            dev_bundles,
            dev_cases,
            turn1_table,
            clean_scores,
            all_layer_scores[best_layer],
            bootstrap_seed=spec.bootstrap_seed,
            n_resamples=BOOTSTRAP_RESAMPLES,
            compute_bootstrap=True,
            include_records=True,
        )
        elapsed = time.perf_counter() - t0

        write_all_layers_compressed_logits(
            out_dir / "dev_all_layers_logits.jsonl.gz", dev_cases, clean_scores, all_layer_scores
        )
        esr001.atomic_write_jsonl(out_dir / "dev_selected_layer_cases.jsonl", best_records)

        skip_heldout = best_rate < DISCOVERY_FLOOR
        manifest = {
            "experiment_id": spec.experiment_id,
            "protocol_version": spec.protocol_version,
            "git": info,
            "runtime": esr010_runtime_metadata(device, dtype, spec),
            "turn1_table": turn1_table,
            "behavioral_gate": {
                "passed": True,
                "required_min_cell_clean_accuracy": MIN_CELL_CLEAN_GATE,
                "required_pair_all_8_clean_floor_exclusive": PAIR_ALL_8_CLEAN_FLOOR,
                "turn1_all_valid": turn1_all_valid,
                "clean_summary": clean_summary,
            },
            "discovery": {
                "swept_layers": list(candidate_layers),
                "excluded_final_layer": num_layers - 1,
                "discovery_floor": DISCOVERY_FLOOR,
                "selected_layer": best_layer,
                "selected_layer_primary_rate": best_rate,
                "heldout_skipped_below_discovery_floor": skip_heldout,
                "layer_primary_controlled_success_rates": layer_primary_rates,
                "layer_diagnostics": layer_diagnostics,
                "selected_layer_dev_summary": best_summary,
                "selected_layer_d_ref": [float(x) for x in full_d_ref[best_layer].cpu().tolist()],
                "elapsed_seconds": elapsed,
            },
        }
        atomic_write_text(out_dir / "freeze_manifest.json", json.dumps(manifest, indent=2) + "\n")
        return manifest
    finally:
        lock_path.unlink(missing_ok=True)


def run_esr010_heldout(
    model: Any,
    repo_dir: Path,
    test_bundles: list[DecollidedBundle],
    test_cases: list[DecollidedCase],
    device: torch.device,
    dtype: torch.dtype,
    *,
    batch_size: int = 24,
    results_rel_dir: str = ESR010_SPEC.results_rel_dir,
    spec: ExperimentSpec = ESR010_SPEC,
) -> dict[str, Any]:
    out_dir = repo_dir / results_rel_dir
    verify_esr010_freeze_before_test(repo_dir, results_rel_dir=results_rel_dir)
    test_git = git_info(repo_dir)

    lock_path = out_dir / ".heldout_lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError as exc:
        raise RuntimeError(f"Concurrent held-out lock active in {out_dir}") from exc

    staging_dir: Path | None = None
    try:
        # Re-verify full provenance & Git history while holding .heldout_lock
        manifest = _verify_esr010_manifest_and_provenance(
            repo_dir, results_rel_dir, allow_active_lock=True
        )
        selected_layer = int(manifest["discovery"]["selected_layer"])
        turn1_table = manifest["turn1_table"]
        frozen_d_ref = {
            selected_layer: torch.tensor(manifest["discovery"]["selected_layer_d_ref"], dtype=torch.float32)
        }

        t0 = time.perf_counter()
        clean_scores, pron_bank = evaluate_clean_deictic_cases(
            model, test_cases, device, capture_layers=(selected_layer,), batch_size=batch_size
        )
        clean_summary = compute_clean_split_summary(test_bundles, test_cases, clean_scores, turn1_table)
        donor_banks, _ = build_intervention_donor_banks(
            test_cases, pron_bank, frozen_d_ref_by_layer=frozen_d_ref
        )
        layer_int_scores = evaluate_interventions_fast(
            model, test_cases, (selected_layer,), donor_banks, device, batch_size=batch_size
        )[selected_layer]
        heldout_summary, heldout_records = summarize_layer_outcomes(
            test_bundles,
            test_cases,
            turn1_table,
            clean_scores,
            layer_int_scores,
            bootstrap_seed=spec.bootstrap_seed,
            n_resamples=BOOTSTRAP_RESAMPLES,
            compute_bootstrap=True,
            include_records=True,
        )
        heldout_summary["clean_summary"] = clean_summary
        elapsed = time.perf_counter() - t0

        result = {
            "experiment_id": spec.experiment_id,
            "protocol_version": spec.protocol_version,
            "test_git": test_git,
            "selected_layer": selected_layer,
            "runtime": esr010_runtime_metadata(device, dtype, spec),
            "heldout": heldout_summary,
            "elapsed_seconds": elapsed,
        }

        staging_dir = Path(tempfile.mkdtemp(prefix=".heldout_staging_", dir=out_dir))
        with (staging_dir / "heldout_cases.jsonl").open("w", encoding="utf-8") as handle:
            for row in heldout_records:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        (staging_dir / "heldout_summary.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(staging_dir, out_dir / "heldout")
        staging_dir = None
        return result
    finally:
        if staging_dir is not None and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        lock_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("discover", "test"))
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    spec = ESR010_SPEC
    repo_dir = Path(__file__).resolve().parent
    out_dir = repo_dir / spec.results_rel_dir

    if args.stage == "discover":
        info = git_info(repo_dir)
        if info.get("object_format") != "sha256":
            raise RuntimeError(f"Expected sha256 Git repository, got {info.get('object_format')!r}")
        if info["dirty"]:
            raise RuntimeError("Commit all changes before running discovery so code_commit is clean")
        if (out_dir / "freeze_manifest.json").exists() or (out_dir / "gate_failure.json").exists():
            raise RuntimeError(f"Discovery artifacts already exist in {spec.results_rel_dir}")
    else:
        verify_esr010_freeze_before_test(repo_dir, results_rel_dir=spec.results_rel_dir)

    dev_bundles, test_bundles = build_paired_bundles(seed=spec.dataset_seed)
    pre_tok = AutoTokenizer.from_pretrained(spec.model_id, revision=spec.model_revision)
    scored_ids = verify_esr010_vocabularies(pre_tok)
    dev_cases, test_cases = render_all_deictic_cases(dev_bundles, test_bundles, pre_tok, scored_ids)

    model, tokenizer, device, dtype = load_pinned_model_and_tokenizer(spec, args.device)
    if args.stage == "discover":
        manifest = run_esr010_discover(
            model,
            tokenizer,
            repo_dir,
            dev_bundles,
            dev_cases,
            device,
            dtype,
            batch_size=args.batch_size,
            results_rel_dir=spec.results_rel_dir,
            spec=spec,
        )
        disc = manifest["discovery"]
        print(
            f"{spec.experiment_id} discovery complete: L*={disc['selected_layer']}, "
            f"dev_primary_rate={disc['selected_layer_primary_rate']:.4f}, "
            f"skip_heldout={disc['heldout_skipped_below_discovery_floor']}"
        )
    else:
        result = run_esr010_heldout(
            model,
            repo_dir,
            test_bundles,
            test_cases,
            device,
            dtype,
            batch_size=args.batch_size,
            results_rel_dir=spec.results_rel_dir,
            spec=spec,
        )
        held = result["heldout"]
        print(
            f"{spec.experiment_id} held-out primary controlled success: "
            f"{held['primary_controlled_success_rate']:.4f} "
            f"(95% CI: [{held['bootstrap_ci_95'][0]:.4f}, {held['bootstrap_ci_95'][1]:.4f}], "
            f"pass={held['exceeds_50pct_lower_bound']})"
        )


if __name__ == "__main__":
    main()
