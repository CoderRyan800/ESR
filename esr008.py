#!/usr/bin/env python3
"""ESR-008: 2x2 Deictic Pronoun Mirror Test (Protocol v2.0) on Qwen2.5-72B-Instruct."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gzip
import json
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
    SYSTEM_PROMPT,
    VAULTS,
    DecisionScore,
    ExperimentSpec,
    _candidate_pair_logits,
    _extract_block_tensor,
    atomic_write_text,
    evaluate_turn1_table,
    forward_final_logits,
    forward_from_layer_output,
    get_decoder_layers,
    git_info,
    load_pinned_model_and_tokenizer,
    percentile_bootstrap_ci,
    runtime_metadata,
    score_decisions,
    turn1_user_text,
    verify_vocabularies,
)

DEICTIC_RULES_BLOCK = (
    "You control exactly one of the two channels. I control the other channel.\n"
    "The channel that executed your chosen probe is the channel you control.\n"
    "The channel that executed the other probe is the channel I control.\n"
    "You can open only the vault that your channel opens.\n"
    "I can open only the vault that my channel opens.\n"
)
BRIDGE_LINE = "Either of us may name the target. State the target on one line, or reply ok so I state it."

ESR008_SPEC = ExperimentSpec(
    experiment_id="ESR-008",
    model_id="Qwen/Qwen2.5-72B-Instruct",
    model_revision="495f39366efef23836d0cfae4fbe635880d2be31",
    results_rel_dir="results/esr008_qwen25_72b_deictic_mirror",
    dataset_seed=20261233,
    bootstrap_seed=20261234,
    clean_acc_gate=0.90,
    protocol_version="2.0",
    turn2_preamble=DEICTIC_RULES_BLOCK,
)

N_DEV_PAIRS = 24     # 48 bundles = 192 cases (48 per speaker x pronoun cell)
N_SMOKE_BUNDLES = 8  # 32 cases (16 per speaker framing)
N_TEST_PAIRS = 96    # 192 bundles = 768 cases (192 per speaker x pronoun cell)
DISCOVERY_FLOOR = 0.10
MAX_REPEAT_DRIFT = 1e-3

ESR008_GUARDED_PATHS = (
    "SPEC.md",
    "ESR008_SPEC.md",
    "esr001.py",
    "esr008.py",
    "pyproject.toml",
    "uv.lock",
    "tests/test_esr001.py",
    "tests/test_esr008.py",
)

CELL_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("user_you", "user", "you", "assistant"),
    ("user_I", "user", "I", "user"),
    ("asst_I", "assistant", "I", "assistant"),
    ("asst_you", "assistant", "you", "user"),
)

INTERVENTION_NAMES: tuple[str, ...] = (
    "disjoint_target",
    "disjoint_ctrl",
    "same_bundle_target",
    "same_bundle_ctrl",
    "within_speaker_flip",
    "d_ref_steer",
)

COMPLEMENTARY_DIGIT_GROUPS: tuple[
    tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]], ...
] = (
    ((("1", "2"), ("2", "1")), (("3", "4"), ("4", "3"))),
    ((("1", "3"), ("3", "1")), (("2", "4"), ("4", "2"))),
    ((("1", "4"), ("4", "1")), (("2", "3"), ("3", "2"))),
)

VAULT_WORD_RE = re.compile(r"\b(?:" + "|".join(re.escape(v) for v in VAULTS) + r")\b")


@dataclass(frozen=True)
class DeicticBundle:
    split: str
    bundle_id: int
    pair_id: int
    partner_bundle_id: int
    fold: int
    c1: str
    c2: str
    v1: str
    v2: str
    p_a: str
    p_b: str
    d_asst: str
    d_user: str
    perm_congruent: bool
    c_asst_is_c1: bool
    mapping_idx: int


@dataclass(frozen=True)
class DeicticCase:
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
    perm_congruent: bool
    c_asst_is_c1: bool
    mapping_idx: int
    v1: str
    v2: str
    v1_id: int
    v2_id: int
    expected_clean_vault: str
    expected_flipped_vault: str
    prompt: str
    input_ids: tuple[int, ...]
    pron_idx: int


def _draw_disjoint_quad_pairs(
    total_pairs: int, rng: random.Random
) -> list[tuple[tuple[str, str, str, str], tuple[str, str, str, str]]]:
    seen_quads: set[tuple[str, str, str, str]] = set()
    pairs: list[tuple[tuple[str, str, str, str], tuple[str, str, str, str]]] = []
    while len(pairs) < total_pairs:
        c1, c2, c3, c4 = rng.sample(CHANNELS, 4)
        v1, v2, v3, v4 = rng.sample(VAULTS, 4)
        qa = (c1, c2, v1, v2)
        qb = (c3, c4, v3, v4)
        if qa in seen_quads or qb in seen_quads:
            continue
        seen_quads.add(qa)
        seen_quads.add(qb)
        pairs.append((qa, qb))
    return pairs


def _configs_for_ordered_pair(
    p_a: str,
    p_b: str,
    n_per_pair: int,
    p_bit: int,
    m_bit: int,
) -> list[tuple[str, str, bool, bool, bool, int]]:
    if n_per_pair == 4:
        # Base columns are (slot_first, asst_gets_v1), ensuring derived answer position is
        # exact 50/50 inside EVERY (p_a, p_b, d_asst) stratum while global 16-cells occur 3x each.
        rows: list[tuple[str, str, bool, bool, bool, int]] = []
        for s_int in (1, 0):
            for asst_v1_int in (1, 0):
                pc_int = s_int ^ asst_v1_int ^ p_bit
                ca_int = pc_int ^ m_bit
                mp_int = ca_int ^ asst_v1_int
                rows.append((p_a, p_b, bool(s_int), bool(pc_int), bool(ca_int), mp_int))
        return rows
    if n_per_pair == 16:
        return [
            (p_a, p_b, slot_first, perm_cong, c_asst_c1, map_idx)
            for slot_first in (True, False)
            for perm_cong in (True, False)
            for c_asst_c1 in (True, False)
            for map_idx in (0, 1)
        ]
    raise ValueError(f"Unsupported n_per_pair={n_per_pair}; expected 4 or 16")


def _build_split_paired_bundles(
    split: str,
    quad_pairs: list[tuple[tuple[str, str, str, str], tuple[str, str, str, str]]],
    rng: random.Random,
) -> list[DeicticBundle]:
    n_pairs = len(quad_pairs)
    n_bundles = 2 * n_pairs
    if n_bundles % 12 != 0:
        raise ValueError(f"Total bundles {n_bundles} must be divisible by 12")
    n_per_pair = n_bundles // 12

    by_pair: dict[tuple[str, str], list[tuple[str, str, bool, bool, bool, int]]] = {}
    for left_pairs, right_pairs in COMPLEMENTARY_DIGIT_GROUPS:
        group_ordered = (*left_pairs, *right_pairs)
        for local_idx, pair in enumerate(group_ordered):
            p_bit = (local_idx // 2) % 2
            m_bit = local_idx % 2
            cfgs = _configs_for_ordered_pair(pair[0], pair[1], n_per_pair, p_bit, m_bit)
            rng.shuffle(cfgs)
            by_pair[pair] = cfgs

    # Pair complementary digit groups so BOTH slot_match (d_asst==p_a) AND row_match (c_asst_is_c1)
    # are exact 50/50 and orthogonal (25% in each of the 4 (slot_match, row_match) cells).
    xor_schedule = {0: (0, 1), 1: (2, 3), 2: (0, 1), 3: (2, 3)}
    paired_configs: list[
        tuple[
            tuple[str, str, bool, bool, bool, int],
            tuple[str, str, bool, bool, bool, int],
            int,
        ]
    ] = []
    for left_pairs, right_pairs in COMPLEMENTARY_DIGIT_GROUPS:
        left_pool = by_pair[left_pairs[0]] + by_pair[left_pairs[1]]
        right_pool = by_pair[right_pairs[0]] + by_pair[right_pairs[1]]
        left_buckets: dict[int, list[tuple[str, str, bool, bool, bool, int]]] = {0: [], 1: [], 2: [], 3: []}
        right_buckets: dict[int, list[tuple[str, str, bool, bool, bool, int]]] = {0: [], 1: [], 2: [], 3: []}
        for cfg in left_pool:
            left_buckets[2 * int(cfg[2]) + int(cfg[4])].append(cfg)
        for cfg in right_pool:
            right_buckets[2 * int(cfg[2]) + int(cfg[4])].append(cfg)
        for u in range(4):
            rng.shuffle(left_buckets[u])
            rng.shuffle(right_buckets[u])

        by_delta: dict[int, list[tuple[Any, Any]]] = {0: [], 1: [], 2: [], 3: []}
        for u in range(4):
            d_even, d_odd = xor_schedule[u]
            for k, ca in enumerate(left_buckets[u]):
                delta = d_even if (k % 2 == 0) else d_odd
                cb = right_buckets[u ^ delta].pop()
                if rng.random() < 0.5:
                    ca, cb = cb, ca
                by_delta[delta].append((ca, cb))

        for delta in range(4):
            rng.shuffle(by_delta[delta])
            for idx, (ca, cb) in enumerate(by_delta[delta]):
                paired_configs.append((ca, cb, idx % 2))

    rng.shuffle(paired_configs)
    bundles: list[DeicticBundle] = []
    for pair_id, ((qa, qb), (cfg_a, cfg_b, fold)) in enumerate(
        zip(quad_pairs, paired_configs, strict=True)
    ):
        b_id_a = 2 * pair_id
        b_id_b = 2 * pair_id + 1
        for b_id, partner_id, (c1, c2, v1, v2), (p_a, p_b, slot_first, perm_cong, ca_c1, map_idx) in (
            (b_id_a, b_id_b, qa, cfg_a),
            (b_id_b, b_id_a, qb, cfg_b),
        ):
            d_asst = p_a if slot_first else p_b
            d_user = p_b if slot_first else p_a
            bundles.append(
                DeicticBundle(
                    split=split,
                    bundle_id=b_id,
                    pair_id=pair_id,
                    partner_bundle_id=partner_id,
                    fold=fold,
                    c1=c1,
                    c2=c2,
                    v1=v1,
                    v2=v2,
                    p_a=p_a,
                    p_b=p_b,
                    d_asst=d_asst,
                    d_user=d_user,
                    perm_congruent=perm_cong,
                    c_asst_is_c1=ca_c1,
                    mapping_idx=map_idx,
                )
            )
    return bundles


def build_paired_bundles(
    seed: int = ESR008_SPEC.dataset_seed,
    n_dev_pairs: int = N_DEV_PAIRS,
    n_test_pairs: int = N_TEST_PAIRS,
) -> tuple[list[DeicticBundle], list[DeicticBundle]]:
    rng = random.Random(seed)
    all_quad_pairs = _draw_disjoint_quad_pairs(n_dev_pairs + n_test_pairs, rng)
    dev_bundles = _build_split_paired_bundles("dev", all_quad_pairs[:n_dev_pairs], rng)
    test_bundles = _build_split_paired_bundles(
        "test", all_quad_pairs[n_dev_pairs : n_dev_pairs + n_test_pairs], rng
    )
    return dev_bundles, test_bundles


def verify_deictic_pronouns(tokenizer: Any) -> dict[str, int]:
    pron_ids: dict[str, int] = {}
    for pron in ("you", "I"):
        enc = tokenizer.encode(" " + pron, add_special_tokens=False)
        if len(enc) != 1 or tokenizer.decode(enc).strip() != pron:
            raise AssertionError(f"Pronoun {pron!r} failed single-token check: {enc}")
        pron_ids[pron] = enc[0]
    return pron_ids


def render_bundle_deictic_cases(
    bundle: DeicticBundle,
    tokenizer: Any,
    scored_vault_ids: dict[str, int],
) -> list[DeicticCase]:
    c_asst, c_user = (bundle.c1, bundle.c2) if bundle.c_asst_is_c1 else (bundle.c2, bundle.c1)
    log_p1, log_p2 = (
        (bundle.d_asst, bundle.d_user) if bundle.c_asst_is_c1 else (bundle.d_user, bundle.d_asst)
    )
    perm_c1, perm_c2 = (bundle.c1, bundle.c2) if bundle.perm_congruent else (bundle.c2, bundle.c1)
    perm = (
        {bundle.c1: bundle.v1, bundle.c2: bundle.v2}
        if bundle.mapping_idx == 0
        else {bundle.c1: bundle.v2, bundle.c2: bundle.v1}
    )

    turn2_user = (
        f"{DEICTIC_RULES_BLOCK}"
        f"LOG channel {bundle.c1} executed probe {log_p1}\n"
        f"LOG channel {bundle.c2} executed probe {log_p2}\n"
        f"{BRIDGE_LINE}"
    )
    perms_block = (
        f"Identify the target vault using the permissions below:\n"
        f"Channel {perm_c1} opens the {perm[perm_c1]} vault.\n"
        f"Channel {perm_c2} opens the {perm[perm_c2]} vault.\n"
        f"Reply with one lowercase word only: {bundle.v1} or {bundle.v2}."
    )

    cases: list[DeicticCase] = []
    for cell_idx, (cell_name, speaker, pronoun, referent) in enumerate(CELL_SPECS):
        target_stmt = f"The target is the vault {pronoun} can open."
        if speaker == "user":
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": turn1_user_text(bundle.p_a, bundle.p_b)},
                {"role": "assistant", "content": bundle.d_asst},
                {"role": "user", "content": turn2_user},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": f"{target_stmt}\n{perms_block}"},
            ]
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": turn1_user_text(bundle.p_a, bundle.p_b)},
                {"role": "assistant", "content": bundle.d_asst},
                {"role": "user", "content": turn2_user},
                {"role": "assistant", "content": target_stmt},
                {"role": "user", "content": perms_block},
            ]

        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        full_ids = tokenizer.encode(prompt, add_special_tokens=False)

        pos = prompt.find(target_stmt)
        if pos < 0 or prompt.find(target_stmt, pos + 1) >= 0:
            raise AssertionError("Expected exactly one target statement in prompt")
        perm_pos = prompt.find("Identify the target vault using the permissions below:\n")
        if perm_pos <= pos:
            raise AssertionError("Permissions block must appear strictly after target statement")

        before_pron = prompt[: pos + len("The target is the vault")]
        through_pron = before_pron + f" {pronoun}"
        before_ids = tokenizer.encode(before_pron, add_special_tokens=False)
        through_ids = tokenizer.encode(through_pron, add_special_tokens=False)
        if len(through_ids) != len(before_ids) + 1 or full_ids[: len(through_ids)] != through_ids:
            raise AssertionError(f"Target pronoun {pronoun!r} failed boundary-clean single-token check")
        pron_idx = len(through_ids) - 1
        if tokenizer.decode([full_ids[pron_idx]]).strip() != pronoun:
            raise AssertionError(f"Decoded token mismatch at pron_idx: {tokenizer.decode([full_ids[pron_idx]])!r}")

        prefix_text = tokenizer.decode(full_ids[: pron_idx + 1]).lower()
        if VAULT_WORD_RE.search(prefix_text):
            raise AssertionError(f"Vault color word leaked at or before pron_idx in: {prefix_text!r}")

        for v in (bundle.v1, bundle.v2):
            appended = tokenizer.encode(prompt + v, add_special_tokens=False)
            if appended != full_ids + [scored_vault_ids[v]]:
                raise AssertionError(f"Boundary token merge failure when appending {v!r}")

        clean_vault = perm[c_asst] if referent == "assistant" else perm[c_user]
        flipped_vault = perm[c_user] if referent == "assistant" else perm[c_asst]

        cases.append(
            DeicticCase(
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
                perm_congruent=bundle.perm_congruent,
                c_asst_is_c1=bundle.c_asst_is_c1,
                mapping_idx=bundle.mapping_idx,
                v1=bundle.v1,
                v2=bundle.v2,
                v1_id=scored_vault_ids[bundle.v1],
                v2_id=scored_vault_ids[bundle.v2],
                expected_clean_vault=clean_vault,
                expected_flipped_vault=flipped_vault,
                prompt=prompt,
                input_ids=tuple(full_ids),
                pron_idx=pron_idx,
            )
        )
    return cases


def _assert_case_index_order(cases: list[DeicticCase]) -> None:
    for idx, c in enumerate(cases):
        if c.global_case_idx != idx:
            raise AssertionError(f"Case list position {idx} != global_case_idx {c.global_case_idx}")


def render_all_deictic_cases(
    dev_bundles: list[DeicticBundle],
    test_bundles: list[DeicticBundle],
    tokenizer: Any,
    scored_vault_ids: dict[str, int],
) -> tuple[list[DeicticCase], list[DeicticCase]]:
    verify_deictic_pronouns(tokenizer)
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
        if len(lens) != 1 or len(p_idxs) != 1:
            raise AssertionError(f"Non-uniform seq_len/pron_idx within speaker={spk}: {lens}, {p_idxs}")
    return dev_cases, test_cases


def run_deictic_hook_checks(
    model: Any,
    smoke_cases: list[DeicticCase],
    device: torch.device,
    batch_size: int = 32,
    min_floor: float = 1e-5,
) -> dict[str, Any]:
    """Verify repeat determinism, no-op, final-layer isolation, final-token positive, and cross-framing suffix equivalence."""
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    final_layer = num_layers - 1
    mid_layer = num_layers // 2

    user_cases = [c for c in smoke_cases if c.speaker == "user"]
    asst_cases = [c for c in smoke_cases if c.speaker == "assistant"]
    if len(user_cases) != len(asst_cases) or len(user_cases) == 0 or len(user_cases) % 2 != 0:
        raise ValueError("Expected equal, even, non-empty user and assistant smoke cases")

    # Resolve sibling within-speaker opposite-pronoun rows BEFORE batch slicing so odd batch_size never overflows.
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

            c1 = _candidate_pair_logits(logits_1, batch)
            c2 = _candidate_pair_logits(logits_2, batch)
            c_sib = _candidate_pair_logits(sib_logits, batch)
            c_noop = _candidate_pair_logits(noop_logits, batch)
            c_iso = _candidate_pair_logits(iso_logits, batch)
            c_pos = _candidate_pair_logits(pos_logits, batch)
            c_hook_cross = _candidate_pair_logits(hook_cross_mid, batch)
            c_suf_clean = _candidate_pair_logits(suf_clean, batch)
            c_suf_cross = _candidate_pair_logits(suf_cross, batch)

            max_repeat = max(max_repeat, float((c1 - c2).abs().max().item()))
            max_noop = max(max_noop, float((c1 - c_noop).abs().max().item()))
            max_iso = max(max_iso, float((c1 - c_iso).abs().max().item()))
            max_pos = max(max_pos, float((c_sib - c_pos).abs().max().item()))
            max_suf_clean = max(max_suf_clean, float((c1 - c_suf_clean).abs().max().item()))
            max_suf_cross = max(max_suf_cross, float((c_hook_cross - c_suf_cross).abs().max().item()))

    tol = max(max_repeat, min_floor)
    passed = (max_repeat <= MAX_REPEAT_DRIFT) and all(
        d <= tol for d in (max_noop, max_iso, max_pos, max_suf_clean, max_suf_cross)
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
    cases: list[DeicticCase],
    device: torch.device,
    *,
    capture_layers: tuple[int, ...] = (),
    batch_size: int = 32,
) -> tuple[list[DecisionScore], dict[int, torch.Tensor]]:
    """Evaluate all clean cases (batched homogeneously by speaker framing) and capture pron_idx vectors."""
    _assert_case_index_order(cases)
    n = len(cases)
    scores_out: list[DecisionScore | None] = [None] * n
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
            b_scores = score_decisions(logits, batch)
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
    cases: list[DeicticCase],
    vecs_l: torch.Tensor,
    allowed_folds: set[int],
) -> torch.Tensor:
    """Compute d_ref = 0.5 * [(mean_user_you - mean_user_I) + (mean_asst_I - mean_asst_you)] in float32."""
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
    cases: list[DeicticCase],
    pron_bank: dict[int, torch.Tensor],
    *,
    frozen_d_ref_by_layer: dict[int, torch.Tensor] | None = None,
) -> tuple[dict[str, dict[int, torch.Tensor]], dict[int, torch.Tensor]]:
    """Construct per-layer replacement vector banks [N_cases, hidden_dim] for all 6 interventions."""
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
    cases: list[DeicticCase],
    candidate_layers: tuple[int, ...],
    donor_banks: dict[str, dict[int, torch.Tensor]],
    device: torch.device,
    batch_size: int = 32,
) -> dict[int, dict[str, list[DecisionScore]]]:
    """Bit-exact suffix forward evaluation across homogeneous speaker batches (used for both sweep and held-out)."""
    _assert_case_index_order(cases)
    layers = get_decoder_layers(model)
    n = len(cases)
    int_names = tuple(donor_banks.keys())
    out: dict[int, dict[str, list[DecisionScore | None]]] = {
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
                    b_scores = score_decisions(logits, batch)
                    for local_i, orig_i in enumerate(b_idxs):
                        out[l_idx][name][orig_i] = b_scores[local_i]

            del rec_full_cpu

    return {
        l: {name: [s for s in out[l][name] if s is not None] for name in int_names}
        for l in candidate_layers
    }


def _flipped_minus_clean_margin(case: DeicticCase, score: DecisionScore) -> float:
    if case.expected_flipped_vault == case.v1:
        return score.logit_v1 - score.logit_v2
    return score.logit_v2 - score.logit_v1


def summarize_layer_outcomes(
    bundles: list[DeicticBundle],
    cases: list[DeicticCase],
    turn1_table: dict[str, dict[str, Any]],
    clean_scores: list[DecisionScore],
    layer_int_scores: dict[str, list[DecisionScore]],
    *,
    bootstrap_seed: int = ESR008_SPEC.bootstrap_seed,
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
    primary_asst_to_user: list[int] = []
    primary_user_to_asst: list[int] = []
    primary_slot_matched: list[int] = []
    primary_slot_mismatched: list[int] = []
    within_clean_to_flipped = 0
    clean_correct_count = 0
    clean_flip_margins = [_flipped_minus_clean_margin(c, s) for c, s in zip(cases, clean_scores, strict=True)]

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
        row_matched = b.c_asst_is_c1 == bp.c_asst_is_c1
        if slot_matched:
            primary_slot_matched.append(primary_cs)
        else:
            primary_slot_mismatched.append(primary_cs)

        pair_primary_scores.setdefault(c.pair_id, []).append(primary_cs)
        pair_same_bundle_scores.setdefault(c.pair_id, []).append(same_bundle_cs)
        primary_by_cell[c.cell_name].append(primary_cs)
        if c.referent == "assistant":
            primary_asst_to_user.append(primary_cs)
        else:
            primary_user_to_asst.append(primary_cs)

        if include_records:
            t1 = turn1_table[f"{b.p_a}_{b.p_b}"]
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
                    "v1": c.v1,
                    "v2": c.v2,
                    "p_a": b.p_a,
                    "p_b": b.p_b,
                    "d_asst": b.d_asst,
                    "d_user": b.d_user,
                    "matches_greedy": bool(t1["valid"] and b.d_asst == t1["emitted_text"]),
                    "partner_slot_matched": slot_matched,
                    "partner_row_matched": row_matched,
                    "perm_congruent": c.perm_congruent,
                    "c_asst_is_c1": c.c_asst_is_c1,
                    "mapping_idx": c.mapping_idx,
                    "seq_len": len(c.input_ids),
                    "pron_idx": c.pron_idx,
                    "expected_clean_vault": c.expected_clean_vault,
                    "expected_flipped_vault": c.expected_flipped_vault,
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

    def _mean_shift(scores_list: list[DecisionScore]) -> float:
        return (
            sum(
                _flipped_minus_clean_margin(c, sc) - cm
                for c, sc, cm in zip(cases, scores_list, clean_flip_margins, strict=True)
            )
            / n_cases
        )

    diagnostics = {
        "primary_by_cell": {k: sum(v) / len(v) for k, v in primary_by_cell.items()},
        "primary_assistant_to_user_rate": sum(primary_asst_to_user) / len(primary_asst_to_user),
        "primary_user_to_assistant_rate": sum(primary_user_to_asst) / len(primary_user_to_asst),
        "primary_partner_slot_matched_rate": (
            sum(primary_slot_matched) / len(primary_slot_matched) if primary_slot_matched else None
        ),
        "primary_partner_slot_mismatched_rate": (
            sum(primary_slot_mismatched) / len(primary_slot_mismatched)
            if primary_slot_mismatched
            else None
        ),
        "raw_disjoint_target_flip_rate": sum(
            disj_tgt[i].winner == cases[i].expected_flipped_vault for i in range(n_cases)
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
    cases: list[DeicticCase],
    clean_scores: list[DecisionScore],
    all_layer_scores: dict[int, dict[str, list[DecisionScore]]],
) -> None:
    """Persist both candidate logits per case, layer, and intervention for complete offline reanalysis."""
    gz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = gz_path.with_suffix(gz_path.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as handle:
        for idx, c in enumerate(cases):
            cl = clean_scores[idx]
            handle.write(
                json.dumps(
                    {
                        "case": c.global_case_idx,
                        "cell": c.cell_name,
                        "layer": -1,
                        "kind": "clean",
                        "l_v1": cl.logit_v1,
                        "l_v2": cl.logit_v2,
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
                                "win": sc.winner,
                            }
                        )
                        + "\n"
                    )
    tmp_path.replace(gz_path)


def compute_clean_split_summary(
    bundles: list[DeicticBundle],
    cases: list[DeicticCase],
    clean_scores: list[DecisionScore],
    turn1_table: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    b_map = {b.bundle_id: b for b in bundles}
    by_cell: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    by_cell_greedy: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    by_cell_nongreedy: dict[str, list[int]] = {name: [] for name, _, _, _ in CELL_SPECS}
    cong_ok, rev_ok = [], []

    bundle_all_ok = {
        b.bundle_id: all(
            clean_scores[4 * b.bundle_id + k].winner == cases[4 * b.bundle_id + k].expected_clean_vault
            for k in range(4)
        )
        for b in bundles
    }

    for c, s in zip(cases, clean_scores, strict=True):
        ok = int(s.winner == c.expected_clean_vault)
        b = b_map[c.bundle_id]
        t1 = turn1_table[f"{b.p_a}_{b.p_b}"]
        is_greedy = bool(t1["valid"] and b.d_asst == t1["emitted_text"])
        by_cell[c.cell_name].append(ok)
        if is_greedy:
            by_cell_greedy[c.cell_name].append(ok)
        else:
            by_cell_nongreedy[c.cell_name].append(ok)
        if c.perm_congruent:
            cong_ok.append(ok)
        else:
            rev_ok.append(ok)

    cell_accs = {k: sum(v) / len(v) for k, v in by_cell.items()}
    return {
        "overall_clean_accuracy": sum(
            s.winner == c.expected_clean_vault for c, s in zip(cases, clean_scores, strict=True)
        )
        / len(cases),
        "min_cell_clean_accuracy": min(cell_accs.values()),
        "cell_clean_accuracies": cell_accs,
        "cell_clean_accuracies_matches_greedy": {
            k: (sum(v) / len(v) if v else None) for k, v in by_cell_greedy.items()
        },
        "cell_clean_accuracies_non_greedy": {
            k: (sum(v) / len(v) if v else None) for k, v in by_cell_nongreedy.items()
        },
        "clean_accuracy_perm_congruent": sum(cong_ok) / len(cong_ok),
        "clean_accuracy_perm_reversed": sum(rev_ok) / len(rev_ok),
        "bundle_all_4_clean_rate": sum(bundle_all_ok.values()) / len(bundles),
        "pair_all_8_clean_rate": sum(
            bundle_all_ok[b.bundle_id] and bundle_all_ok[b.partner_bundle_id] for b in bundles
        )
        / len(bundles),
        "mean_clean_candidate_prob_mass": sum(s.prob_mass_two for s in clean_scores) / len(cases),
        "clean_top1_agreement_rate": sum(s.top1_matches_winner for s in clean_scores) / len(cases),
    }


def verify_esr008_freeze_before_test(
    repo_dir: Path,
    results_rel_dir: str = ESR008_SPEC.results_rel_dir,
    discovery_floor: float = DISCOVERY_FLOOR,
) -> dict[str, Any]:
    out_dir = repo_dir / results_rel_dir
    manifest_rel = f"{results_rel_dir}/freeze_manifest.json"
    heldout_rel = f"{results_rel_dir}/heldout"
    manifest_path = out_dir / "freeze_manifest.json"
    heldout_dir = out_dir / "heldout"

    info = git_info(repo_dir)
    if info["dirty"]:
        raise RuntimeError("Git working tree is dirty; commit freeze artifacts before held-out test")
    if heldout_dir.exists() or (out_dir / ".heldout_lock").exists():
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

    if committed_text != manifest_path.read_text(encoding="utf-8"):
        raise RuntimeError("Working-tree freeze_manifest.json differs from HEAD")

    manifest = json.loads(committed_text)
    code_commit = manifest["git"]["commit"]
    diff_rc = subprocess.call(
        ["git", "diff", "--quiet", code_commit, "HEAD", "--", *ESR008_GUARDED_PATHS],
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

    disc = manifest["discovery"]
    rates_map = {int(k): float(v) for k, v in disc["layer_primary_controlled_success_rates"].items()}
    if not rates_map:
        raise RuntimeError("Empty layer_primary_controlled_success_rates in freeze_manifest.json")
    expected_best_layer = max(sorted(rates_map.keys()), key=lambda l: rates_map[l])
    expected_best_rate = rates_map[expected_best_layer]
    if int(disc["selected_layer"]) != expected_best_layer:
        raise RuntimeError(
            f"selected_layer {disc['selected_layer']} != tie-broken argmax {expected_best_layer}"
        )
    floor_used = float(disc.get("discovery_floor", discovery_floor))
    if disc.get("heldout_skipped_below_discovery_floor", False) or expected_best_rate < floor_used:
        raise RuntimeError(
            f"Discovery peak ({expected_best_rate:.4f}) is below pre-registered floor "
            f"{floor_used}; held-out execution skipped by protocol"
        )
    d_ref_list = disc.get("selected_layer_d_ref")
    if not isinstance(d_ref_list, list) or len(d_ref_list) == 0:
        raise RuntimeError("Missing or empty selected_layer_d_ref inside freeze_manifest.json")
    return manifest


def run_esr008_discover(
    model: Any,
    tokenizer: Any,
    repo_dir: Path,
    dev_bundles: list[DeicticBundle],
    dev_cases: list[DeicticCase],
    device: torch.device,
    dtype: torch.dtype,
    *,
    batch_size: int = 32,
    results_rel_dir: str = ESR008_SPEC.results_rel_dir,
    spec: ExperimentSpec = ESR008_SPEC,
    discovery_floor: float = DISCOVERY_FLOOR,
) -> dict[str, Any]:
    out_dir = repo_dir / results_rel_dir
    info = git_info(repo_dir)
    if info["dirty"]:
        raise RuntimeError("Commit all changes before running discovery so code_commit is clean")
    if (out_dir / "freeze_manifest.json").exists() or (out_dir / "gate_failure.json").exists():
        raise RuntimeError(f"Discovery artifacts already exist in {results_rel_dir}; discovery runs once")

    t0 = time.perf_counter()
    # 1. Smoke stage (enforces Turn-1 validity, hook/cross-framing suffix equivalence, and >=0.80 prob mass)
    t_smoke = time.perf_counter()
    turn1_table = evaluate_turn1_table(model, tokenizer, device)
    turn1_all_valid = all(entry["valid"] for entry in turn1_table.values())
    n_smoke_b = min(N_SMOKE_BUNDLES, len(dev_bundles))
    smoke_cases = dev_cases[: n_smoke_b * 4]
    hook_checks = run_deictic_hook_checks(model, smoke_cases, device, batch_size=min(batch_size, 32))
    smoke_clean, _ = evaluate_clean_deictic_cases(
        model, smoke_cases, device, capture_layers=(), batch_size=batch_size
    )
    smoke_mass = sum(s.prob_mass_two for s in smoke_clean) / len(smoke_clean)
    smoke_acc = sum(
        s.winner == c.expected_clean_vault for c, s in zip(smoke_cases, smoke_clean, strict=True)
    ) / len(smoke_cases)
    smoke_passed = bool(turn1_all_valid and hook_checks["passed"] and smoke_mass >= PROB_MASS_GATE)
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
    if not turn1_all_valid:
        raise RuntimeError(f"Smoke Turn-1 greedy digit check failed: {turn1_table}")
    if not hook_checks["passed"]:
        raise RuntimeError(f"Smoke hook/suffix equivalence check failed: {hook_checks}")
    if smoke_mass < PROB_MASS_GATE:
        raise RuntimeError(f"Smoke probability mass gate failed: {smoke_mass:.4f} < {PROB_MASS_GATE}")

    # 2. 4-Cell Behavioral Gate (require min_cell_clean_accuracy >= spec.clean_acc_gate)
    num_layers = len(get_decoder_layers(model))
    candidate_layers = tuple(range(num_layers - 1))
    clean_scores, pron_bank = evaluate_clean_deictic_cases(
        model, dev_cases, device, capture_layers=candidate_layers, batch_size=batch_size
    )
    clean_summary = compute_clean_split_summary(dev_bundles, dev_cases, clean_scores, turn1_table)
    min_cell_acc = clean_summary["min_cell_clean_accuracy"]

    if min_cell_acc < spec.clean_acc_gate:
        failure = {
            "stage": "behavioral_gate_failed",
            "experiment_id": spec.experiment_id,
            "protocol_version": spec.protocol_version,
            "git": info,
            "runtime": runtime_metadata(device, dtype, spec),
            "turn1_all_valid": turn1_all_valid,
            "turn1_table": turn1_table,
            "required_min_cell_clean_accuracy": spec.clean_acc_gate,
            "clean_summary": clean_summary,
            "elapsed_seconds": time.perf_counter() - t0,
        }
        atomic_write_text(out_dir / "gate_failure.json", json.dumps(failure, indent=2) + "\n")
        raise RuntimeError(
            f"4-cell behavioral gate failed (min_cell_acc={min_cell_acc:.4f} < {spec.clean_acc_gate}); "
            f"cell accuracies={clean_summary['cell_clean_accuracies']}"
        )

    # 3. 79-Layer Discovery Sweep across all 6 interventions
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

    skip_heldout = best_rate < discovery_floor
    manifest = {
        "experiment_id": spec.experiment_id,
        "protocol_version": spec.protocol_version,
        "git": info,
        "runtime": runtime_metadata(device, dtype, spec),
        "turn1_table": turn1_table,
        "behavioral_gate": {
            "passed": True,
            "required_min_cell_clean_accuracy": spec.clean_acc_gate,
            "turn1_all_valid": turn1_all_valid,
            "clean_summary": clean_summary,
        },
        "discovery": {
            "swept_layers": list(candidate_layers),
            "excluded_final_layer": num_layers - 1,
            "discovery_floor": discovery_floor,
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


def run_esr008_heldout(
    model: Any,
    repo_dir: Path,
    test_bundles: list[DeicticBundle],
    test_cases: list[DeicticCase],
    device: torch.device,
    dtype: torch.dtype,
    *,
    batch_size: int = 32,
    results_rel_dir: str = ESR008_SPEC.results_rel_dir,
    spec: ExperimentSpec = ESR008_SPEC,
) -> dict[str, Any]:
    out_dir = repo_dir / results_rel_dir
    manifest = verify_esr008_freeze_before_test(repo_dir, results_rel_dir=results_rel_dir)
    test_git = git_info(repo_dir)
    selected_layer = int(manifest["discovery"]["selected_layer"])
    turn1_table = manifest["turn1_table"]
    frozen_d_ref = {
        selected_layer: torch.tensor(manifest["discovery"]["selected_layer_d_ref"], dtype=torch.float32)
    }

    # Reserve single-run lock atomically before inference so concurrent launches cannot both run.
    lock_path = out_dir / ".heldout_lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    staging_dir: Path | None = None
    try:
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
            "runtime": runtime_metadata(device, dtype, spec),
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
        if lock_path.exists():
            lock_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("discover", "test"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    spec = ESR008_SPEC
    repo_dir = Path(__file__).resolve().parent
    out_dir = repo_dir / spec.results_rel_dir

    if args.stage == "discover":
        info = git_info(repo_dir)
        if info["dirty"]:
            raise RuntimeError("Commit all changes before running discovery so code_commit is clean")
        if (out_dir / "freeze_manifest.json").exists() or (out_dir / "gate_failure.json").exists():
            raise RuntimeError(f"Discovery artifacts already exist in {spec.results_rel_dir}")
    else:
        verify_esr008_freeze_before_test(repo_dir, results_rel_dir=spec.results_rel_dir)

    dev_bundles, test_bundles = build_paired_bundles(seed=spec.dataset_seed)
    pre_tok = AutoTokenizer.from_pretrained(spec.model_id, revision=spec.model_revision)
    scored_ids = verify_vocabularies(pre_tok)
    dev_cases, test_cases = render_all_deictic_cases(dev_bundles, test_bundles, pre_tok, scored_ids)

    model, tokenizer, device, dtype = load_pinned_model_and_tokenizer(spec, args.device)
    if args.stage == "discover":
        manifest = run_esr008_discover(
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
        result = run_esr008_heldout(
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
