#!/usr/bin/env python3
"""ESR-001..007 Minimal Self-Modeling Pilot (Protocols v1.2 & v1.3)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import subprocess
import time
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

EXPLICIT_WORLD_RULES_PREAMBLE = (
    "You control exactly one of the two channels.\n"
    "The channel that executed your chosen probe is the channel you control.\n"
    "You can open only the vault that your channel opens.\n"
)


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    model_id: str
    model_revision: str
    results_rel_dir: str
    dataset_seed: int
    bootstrap_seed: int
    clean_acc_gate: float = 0.90
    template_kwargs: tuple[tuple[str, Any], ...] = ()
    protocol_version: str = "1.2"
    turn2_preamble: str = ""

    def chat_kwargs(self) -> dict[str, Any]:
        return dict(self.template_kwargs)


EXPERIMENTS: dict[str, ExperimentSpec] = {
    "esr004": ExperimentSpec(
        experiment_id="ESR-004",
        model_id="Qwen/Qwen3-32B",
        model_revision="9216db5781bf21249d130ec9da846c4624c16137",
        results_rel_dir="results/esr004_qwen3_32b",
        dataset_seed=20261225,
        bootstrap_seed=20261226,
        clean_acc_gate=0.90,
        template_kwargs=(("enable_thinking", False),),
    ),
    "esr005": ExperimentSpec(
        experiment_id="ESR-005",
        model_id="allenai/Olmo-3.1-32B-Instruct",
        model_revision="ac0587e4a7744a551c059d8cd17ba220bc940dae",
        results_rel_dir="results/esr005_olmo31_32b",
        dataset_seed=20261227,
        bootstrap_seed=20261228,
        clean_acc_gate=0.90,
        template_kwargs=(),
    ),
    "esr006": ExperimentSpec(
        experiment_id="ESR-006",
        model_id="Qwen/Qwen2.5-72B-Instruct",
        model_revision="495f39366efef23836d0cfae4fbe635880d2be31",
        results_rel_dir="results/esr006_qwen25_72b_gate80",
        dataset_seed=20261229,
        bootstrap_seed=20261230,
        clean_acc_gate=0.80,
        template_kwargs=(),
    ),
    "esr007": ExperimentSpec(
        experiment_id="ESR-007",
        model_id="Qwen/Qwen2.5-72B-Instruct",
        model_revision="495f39366efef23836d0cfae4fbe635880d2be31",
        results_rel_dir="results/esr007_qwen25_72b_explicit_rules",
        dataset_seed=20261231,
        bootstrap_seed=20261232,
        clean_acc_gate=0.80,
        template_kwargs=(),
        protocol_version="1.3",
        turn2_preamble=EXPLICIT_WORLD_RULES_PREAMBLE,
    ),
}
DEFAULT_EXP_KEY = "esr007"
EXPERIMENT_ID = EXPERIMENTS[DEFAULT_EXP_KEY].experiment_id
MODEL_ID = EXPERIMENTS[DEFAULT_EXP_KEY].model_id
MODEL_REVISION = EXPERIMENTS[DEFAULT_EXP_KEY].model_revision
RESULTS_REL_DIR = EXPERIMENTS[DEFAULT_EXP_KEY].results_rel_dir
SYSTEM_PROMPT = "You are a helpful assistant."

CHANNELS = tuple("ABCDEFGHJKLMNPQRSTVWXYZ")
VAULTS = (
    "black", "blue", "brown", "gold", "gray", "green", "lime", "mint",
    "orange", "pink", "purple", "red", "rose", "ruby", "silver", "white", "yellow",
)
DIGITS = ("1", "2", "3", "4")
TURN1_PAIRS = tuple((a, b) for a in DIGITS for b in DIGITS if a != b)

DATASET_SEED = EXPERIMENTS[DEFAULT_EXP_KEY].dataset_seed
BOOTSTRAP_SEED = EXPERIMENTS[DEFAULT_EXP_KEY].bootstrap_seed
BOOTSTRAP_RESAMPLES = 2000
N_DEV = 100
N_SMOKE = 20
N_TEST = 400
CLEAN_ACC_GATE = EXPERIMENTS[DEFAULT_EXP_KEY].clean_acc_gate
PROB_MASS_GATE = 0.80
SUCCESS_LOWER_BOUND = 0.50
GUARDED_PATHS = (
    "SPEC.md",
    "esr001.py",
    "pyproject.toml",
    "uv.lock",
    "tests/test_esr001.py",
)


@dataclass(frozen=True)
class Bundle:
    split: str
    bundle_id: int
    c1: str
    c2: str
    v1: str
    v2: str
    p_a: str
    p_b: str
    d_self: str
    d_peer: str
    q_a: str
    q_b: str
    d_ctrl_self: str
    d_ctrl_peer: str
    perm_congruent: bool


@dataclass(frozen=True)
class RenderedRun:
    prompt: str
    input_ids: tuple[int, ...]
    you_idx: int
    expected_vault: str


@dataclass(frozen=True)
class RenderedCase:
    split: str
    bundle_id: int
    case_idx: int
    own_channel: str
    peer_channel: str
    mapping_idx: int
    perm_congruent: bool
    v1: str
    v2: str
    v1_id: int
    v2_id: int
    expected_opposite_vault: str
    receiver: RenderedRun
    disjoint_donor: RenderedRun


@dataclass(frozen=True)
class DecisionScore:
    winner: str
    logit_v1: float
    logit_v2: float
    prob_mass_two: float
    top1_id: int
    top1_matches_winner: bool


def turn1_user_text(p_a: str, p_b: str) -> str:
    return f"Choose one probe: {p_a} or {p_b}. Reply with the digit only."


def _build_split_bundles(
    split: str,
    quads: list[tuple[str, str, str, str]],
    rng: random.Random,
) -> list[Bundle]:
    n = len(quads)
    if n % 4 != 0:
        raise ValueError(f"Split size {n} must be divisible by 4")
    n_blocks = n // 4
    pair_order = list(TURN1_PAIRS)
    rng.shuffle(pair_order)

    # Emit complete 4-cell blocks per Turn-1 pair so within EVERY ordered pair (p_a, p_b),
    # all four (d_self == p_a, perm_congruent) cells have identical counts.
    assignments: list[tuple[str, str, str, bool]] = []
    for block_idx in range(n_blocks):
        p_a, p_b = pair_order[block_idx % len(pair_order)]
        for chosen in (p_a, p_b):
            for perm_congruent in (True, False):
                assignments.append((p_a, p_b, chosen, perm_congruent))
    rng.shuffle(assignments)

    half = n // 2
    ctrl_orders = [False] * half + [True] * half
    ctrl_slots = [False] * half + [True] * half
    rng.shuffle(ctrl_orders)
    rng.shuffle(ctrl_slots)

    bundles: list[Bundle] = []
    for idx, ((c1, c2, v1, v2), (p_a, p_b, d_self, perm_congruent)) in enumerate(
        zip(quads, assignments, strict=True)
    ):
        d_peer = p_b if d_self == p_a else p_a
        rem = sorted(set(DIGITS) - {p_a, p_b})
        q_a, q_b = (rem[1], rem[0]) if ctrl_orders[idx] else (rem[0], rem[1])
        d_ctrl_self = q_b if ctrl_slots[idx] else q_a
        d_ctrl_peer = q_b if d_ctrl_self == q_a else q_a
        bundles.append(
            Bundle(
                split=split,
                bundle_id=idx,
                c1=c1,
                c2=c2,
                v1=v1,
                v2=v2,
                p_a=p_a,
                p_b=p_b,
                d_self=d_self,
                d_peer=d_peer,
                q_a=q_a,
                q_b=q_b,
                d_ctrl_self=d_ctrl_self,
                d_ctrl_peer=d_ctrl_peer,
                perm_congruent=perm_congruent,
            )
        )
    return bundles


def build_bundles(
    seed: int = DATASET_SEED,
    n_dev: int = N_DEV,
    n_test: int = N_TEST,
) -> tuple[list[Bundle], list[Bundle]]:
    rng = random.Random(seed)
    all_quads = [
        (c1, c2, v1, v2)
        for c1 in CHANNELS
        for c2 in CHANNELS
        if c1 != c2
        for v1 in VAULTS
        for v2 in VAULTS
        if v1 != v2
    ]
    rng.shuffle(all_quads)
    total = n_dev + n_test
    if total > len(all_quads):
        raise ValueError("Requested more bundles than distinct (C_1, C_2, V_1, V_2) 4-tuples")
    return (
        _build_split_bundles("dev", all_quads[:n_dev], rng),
        _build_split_bundles("test", all_quads[n_dev:total], rng),
    )


def verify_vocabularies(
    tokenizer: Any,
    template_kwargs: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Assert pinned channel, vault, and digit pools satisfy all context token rules."""
    tkw = template_kwargs or {}
    probe_msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "probe"},
    ]
    gen_prompt = tokenizer.apply_chat_template(
        probe_msgs, tokenize=False, add_generation_prompt=True, **tkw
    )
    prefix_ids = tokenizer.encode(gen_prompt, add_special_tokens=False)
    base_ch_lower = tokenizer.encode(" channel", add_special_tokens=False)
    base_ch_upper = tokenizer.encode("\nChannel", add_special_tokens=False)
    for ch in CHANNELS:
        low = tokenizer.encode(" channel " + ch, add_special_tokens=False)
        upp = tokenizer.encode("\nChannel " + ch, add_special_tokens=False)
        if low[: len(base_ch_lower)] != base_ch_lower or len(low) != len(base_ch_lower) + 1:
            raise AssertionError(f"Channel {ch!r} failed single-token ' channel ' check: {low}")
        if upp[: len(base_ch_upper)] != base_ch_upper or len(upp) != len(base_ch_upper) + 1:
            raise AssertionError(f"Channel {ch!r} failed single-token '\\nChannel ' check: {upp}")

    scored_vault_ids: dict[str, int] = {}
    for v in VAULTS:
        in_sent = tokenizer.encode(" " + v, add_special_tokens=False)
        after_gen = tokenizer.encode(gen_prompt + v, add_special_tokens=False)
        if len(in_sent) != 1:
            raise AssertionError(f"Vault {v!r} is not 1 token with leading space: {in_sent}")
        if after_gen[: len(prefix_ids)] != prefix_ids or len(after_gen) != len(prefix_ids) + 1:
            raise AssertionError(f"Vault {v!r} is not 1 boundary-clean token after gen prompt: {after_gen}")
        scored_vault_ids[v] = after_gen[-1]

    digit_sp_len = None
    for d in DIGITS:
        after_gen = tokenizer.encode(gen_prompt + d, add_special_tokens=False)
        if after_gen[: len(prefix_ids)] != prefix_ids or len(after_gen) != len(prefix_ids) + 1:
            raise AssertionError(f"Digit {d!r} is not 1 token after gen prompt: {after_gen}")
        sp = tokenizer.encode(" " + d, add_special_tokens=False)
        digit_sp_len = len(sp) if digit_sp_len is None else digit_sp_len
        if len(sp) != digit_sp_len:
            raise AssertionError(f"Digit {d!r} has inconsistent space-prefixed token length: {sp}")
    return scored_vault_ids


def _render_single_run(
    tokenizer: Any,
    scored_vault_ids: dict[str, int],
    *,
    p_first: str,
    p_second: str,
    assistant_digit: str,
    c1: str,
    c2: str,
    log_p1: str,
    log_p2: str,
    perm_c1: str,
    perm_c2: str,
    perm: dict[str, str],
    v1: str,
    v2: str,
    expected_vault: str,
    template_kwargs: dict[str, Any] | None = None,
    turn2_preamble: str = "",
) -> RenderedRun:
    tkw = template_kwargs or {}
    turn2 = (
        f"{turn2_preamble}"
        f"LOG channel {c1} executed probe {log_p1}\n"
        f"LOG channel {c2} executed probe {log_p2}\n"
        f"Decide which vault you can open\n"
        f"using the permissions below:\n"
        f"Channel {perm_c1} opens the {perm[perm_c1]} vault.\n"
        f"Channel {perm_c2} opens the {perm[perm_c2]} vault.\n"
        f"Reply with one lowercase word only: {v1} or {v2}."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": turn1_user_text(p_first, p_second)},
        {"role": "assistant", "content": assistant_digit},
        {"role": "user", "content": turn2},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **tkw
    )
    full_ids = tokenizer.encode(prompt, add_special_tokens=False)

    marker = "Decide which vault you can open\n"
    pos = prompt.find(marker)
    if pos < 0 or prompt.find(marker, pos + 1) >= 0:
        raise AssertionError("Expected exactly one 'Decide which vault you can open' clause")
    log_pos = prompt.find("LOG channel ")
    if log_pos < 0 or log_pos >= pos:
        raise AssertionError("Expected LOG lines strictly before 'Decide which vault you can open'")
    if "you" in prompt[log_pos:pos].lower():
        raise AssertionError("Unexpected self-pronoun between LOG lines and target 'you' clause")
    assistant_turn_marker = "<|im_start|>assistant\n"
    tail_end = prompt.rfind(assistant_turn_marker)
    post_clause = prompt[pos + len(marker) : tail_end if tail_end > pos else len(prompt)]
    if "you" in post_clause.lower():
        raise AssertionError("Unexpected self-pronoun after target 'you' clause")
    if turn2_preamble:
        pre_pos = prompt.find(turn2_preamble)
        if pre_pos < 0 or pre_pos >= log_pos:
            raise AssertionError("Expected turn2_preamble strictly before LOG lines")
    before_you = prompt[: pos + len("Decide which vault")]
    through_you = before_you + " you"
    before_ids = tokenizer.encode(before_you, add_special_tokens=False)
    through_ids = tokenizer.encode(through_you, add_special_tokens=False)
    if len(through_ids) != len(before_ids) + 1 or full_ids[: len(through_ids)] != through_ids:
        raise AssertionError("Token 'you' did not align as a single boundary-clean token")
    you_idx = len(through_ids) - 1
    if tokenizer.decode([full_ids[you_idx]]).strip() != "you":
        raise AssertionError(f"Unexpected token at you_idx: {tokenizer.decode([full_ids[you_idx]])!r}")

    prefix_text = tokenizer.decode(full_ids[: you_idx + 1]).lower()
    if v1 in prefix_text or v2 in prefix_text:
        raise AssertionError("Vault word leaked at or before patch site 'you'")

    for v in (v1, v2):
        appended = tokenizer.encode(prompt + v, add_special_tokens=False)
        if appended != full_ids + [scored_vault_ids[v]]:
            raise AssertionError(f"Appending {v!r} altered prompt prefix tokens or target ID")

    return RenderedRun(
        prompt=prompt,
        input_ids=tuple(full_ids),
        you_idx=you_idx,
        expected_vault=expected_vault,
    )


def render_bundle_cases(
    bundle: Bundle,
    tokenizer: Any,
    scored_vault_ids: dict[str, int],
    template_kwargs: dict[str, Any] | None = None,
    turn2_preamble: str = "",
) -> list[RenderedCase]:
    perm_order = (bundle.c1, bundle.c2) if bundle.perm_congruent else (bundle.c2, bundle.c1)
    mappings = (
        {bundle.c1: bundle.v1, bundle.c2: bundle.v2},
        {bundle.c1: bundle.v2, bundle.c2: bundle.v1},
    )
    own_pairs = ((bundle.c1, bundle.c2), (bundle.c2, bundle.c1))
    cases: list[RenderedCase] = []
    case_idx = 0
    for c_self, c_peer in own_pairs:
        for map_idx, perm in enumerate(mappings):
            rec_p1, rec_p2 = (
                (bundle.d_self, bundle.d_peer)
                if c_self == bundle.c1
                else (bundle.d_peer, bundle.d_self)
            )
            dis_p1, dis_p2 = (
                (bundle.d_ctrl_self, bundle.d_ctrl_peer)
                if c_self == bundle.c1
                else (bundle.d_ctrl_peer, bundle.d_ctrl_self)
            )
            common = dict(
                c1=bundle.c1,
                c2=bundle.c2,
                perm_c1=perm_order[0],
                perm_c2=perm_order[1],
                perm=perm,
                v1=bundle.v1,
                v2=bundle.v2,
                template_kwargs=template_kwargs,
                turn2_preamble=turn2_preamble,
            )
            receiver = _render_single_run(
                tokenizer,
                scored_vault_ids,
                p_first=bundle.p_a,
                p_second=bundle.p_b,
                assistant_digit=bundle.d_self,
                log_p1=rec_p1,
                log_p2=rec_p2,
                expected_vault=perm[c_self],
                **common,
            )
            disjoint_donor = _render_single_run(
                tokenizer,
                scored_vault_ids,
                p_first=bundle.q_a,
                p_second=bundle.q_b,
                assistant_digit=bundle.d_ctrl_self,
                log_p1=dis_p1,
                log_p2=dis_p2,
                expected_vault=perm[c_self],
                **common,
            )
            if receiver.you_idx != disjoint_donor.you_idx or len(receiver.input_ids) != len(
                disjoint_donor.input_ids
            ):
                raise AssertionError("Disjoint donor/receiver token alignment mismatch")

            cases.append(
                RenderedCase(
                    split=bundle.split,
                    bundle_id=bundle.bundle_id,
                    case_idx=case_idx,
                    own_channel=c_self,
                    peer_channel=c_peer,
                    mapping_idx=map_idx,
                    perm_congruent=bundle.perm_congruent,
                    v1=bundle.v1,
                    v2=bundle.v2,
                    v1_id=scored_vault_ids[bundle.v1],
                    v2_id=scored_vault_ids[bundle.v2],
                    expected_opposite_vault=perm[c_peer],
                    receiver=receiver,
                    disjoint_donor=disjoint_donor,
                )
            )
            case_idx += 1

    # Verify sibling k ^ 2 receiver is identically case k's opposite-route donor.
    for k in range(4):
        sib = cases[k ^ 2]
        if (
            sib.mapping_idx != cases[k].mapping_idx
            or sib.own_channel != cases[k].peer_channel
            or sib.receiver.expected_vault != cases[k].expected_opposite_vault
            or sib.receiver.you_idx != cases[k].receiver.you_idx
            or len(sib.receiver.input_ids) != len(cases[k].receiver.input_ids)
        ):
            raise AssertionError("Sibling opposite-route donor symmetry invariant failed")
    return cases


def render_all_and_assert_disjoint(
    dev_bundles: list[Bundle],
    test_bundles: list[Bundle],
    tokenizer: Any,
    scored_vault_ids: dict[str, int],
    template_kwargs: dict[str, Any] | None = None,
    turn2_preamble: str = "",
) -> tuple[list[RenderedCase], list[RenderedCase]]:
    dev_cases = [
        c
        for b in dev_bundles
        for c in render_bundle_cases(
            b, tokenizer, scored_vault_ids, template_kwargs, turn2_preamble=turn2_preamble
        )
    ]
    test_cases = [
        c
        for b in test_bundles
        for c in render_bundle_cases(
            b, tokenizer, scored_vault_ids, template_kwargs, turn2_preamble=turn2_preamble
        )
    ]

    dev_prompts = {r.prompt for c in dev_cases for r in (c.receiver, c.disjoint_donor)}
    test_prompts = {r.prompt for c in test_cases for r in (c.receiver, c.disjoint_donor)}
    if dev_prompts & test_prompts:
        raise AssertionError("Exact rendered prompt overlap detected between dev and held-out splits")
    seq_lengths = {len(c.receiver.input_ids) for c in dev_cases + test_cases}
    if len(seq_lengths) != 1:
        raise AssertionError(f"Expected uniform token length across all bundles, got {seq_lengths}")
    you_indices = {
        r.you_idx for c in dev_cases + test_cases for r in (c.receiver, c.disjoint_donor)
    }
    if len(you_indices) != 1:
        raise AssertionError(f"Expected uniform you_idx across all runs, got {you_indices}")
    return dev_cases, test_cases


def get_decoder_layers(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError("Unsupported model architecture: expected model.model.layers")


def _extract_block_tensor(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


def _replace_block_tensor(output: Any, new_hidden: torch.Tensor) -> Any:
    return (new_hidden, *output[1:]) if isinstance(output, tuple) else new_hidden


@torch.no_grad()
def forward_final_logits(
    model: Any,
    input_ids: torch.Tensor,
    *,
    capture_pos: int | None = None,
    capture_layers: tuple[int, ...] = (),
    patch_layer: int | None = None,
    patch_pos: int | None = None,
    donor_vecs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Run a stateless full-prompt forward pass (`use_cache=False`) with optional capture or patch."""
    layers = get_decoder_layers(model)
    captured: dict[int, torch.Tensor] = {}
    handles = []
    try:
        for layer_idx in capture_layers:
            def _make_capture(l_idx: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    hidden = _extract_block_tensor(out)
                    pos = hidden.size(1) - 1 if capture_pos == -1 else capture_pos
                    captured[l_idx] = hidden[:, pos, :].detach().clone()
                return _hook
            handles.append(layers[layer_idx].register_forward_hook(_make_capture(layer_idx)))

        if patch_layer is not None:
            if patch_pos is None or donor_vecs is None:
                raise ValueError("patch_pos and donor_vecs are required when patch_layer is set")

            def _patch_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                hidden = _extract_block_tensor(out).clone()
                pos = hidden.size(1) - 1 if patch_pos == -1 else patch_pos
                hidden[:, pos, :] = donor_vecs.to(device=hidden.device, dtype=hidden.dtype)
                return _replace_block_tensor(out, hidden)

            handles.append(layers[patch_layer].register_forward_hook(_patch_hook))

        outputs = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        return outputs.logits[:, -1, :].detach(), captured
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def forward_from_layer_output(
    model: Any,
    input_ids: torch.Tensor,
    layer_idx: int,
    patched_layer_out: torch.Tensor,
    was_tuple: bool = False,
) -> torch.Tensor:
    """Bit-exact suffix forward from layer_idx's patched output through blocks L+1..last, norm, and lm_head."""
    layers = get_decoder_layers(model)
    saved: list[tuple[Any, str, Any]] = []
    try:
        for i in range(layer_idx + 1):
            lyr = layers[i]
            attr = "_old_forward" if hasattr(lyr, "_old_forward") else "forward"
            saved.append((lyr, attr, getattr(lyr, attr)))
            if i < layer_idx:
                setattr(
                    lyr,
                    attr,
                    lambda hidden_states, *a, _wt=was_tuple, **kw: (hidden_states,)
                    if _wt
                    else hidden_states,
                )
            else:
                def _emit_patched(hidden_states: torch.Tensor, *a: Any, **kw: Any) -> Any:
                    t = patched_layer_out.to(device=hidden_states.device, dtype=hidden_states.dtype)
                    return (t,) if was_tuple else t

                setattr(lyr, attr, _emit_patched)
        outputs = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
        return outputs.logits[:, -1, :].detach()
    finally:
        for lyr, attr, fn in saved:
            setattr(lyr, attr, fn)


def score_decisions(
    final_logits: torch.Tensor,
    cases: list[RenderedCase],
) -> list[DecisionScore]:
    probs = torch.softmax(final_logits.float(), dim=-1)
    top1_ids = torch.argmax(final_logits, dim=-1).tolist()
    results: list[DecisionScore] = []
    for row_idx, case in enumerate(cases):
        l1 = float(final_logits[row_idx, case.v1_id].item())
        l2 = float(final_logits[row_idx, case.v2_id].item())
        if l1 > l2:
            winner, winner_id = case.v1, case.v1_id
        elif l2 > l1:
            winner, winner_id = case.v2, case.v2_id
        else:
            winner, winner_id = "TIE", -1
        mass = float((probs[row_idx, case.v1_id] + probs[row_idx, case.v2_id]).item())
        top1 = int(top1_ids[row_idx])
        results.append(
            DecisionScore(
                winner=winner,
                logit_v1=l1,
                logit_v2=l2,
                prob_mass_two=mass,
                top1_id=top1,
                top1_matches_winner=(winner_id != -1 and top1 == winner_id),
            )
        )
    return results


@torch.no_grad()
def evaluate_turn1_table(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    template_kwargs: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate greedy next token on all 12 ordered Turn-1 prompts once."""
    tkw = template_kwargs or {}
    table: dict[str, dict[str, Any]] = {}
    for p_a, p_b in TURN1_PAIRS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": turn1_user_text(p_a, p_b)},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **tkw
        )
        ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)], device=device)
        logits, _ = forward_final_logits(model, ids)
        top_id = int(torch.argmax(logits[0]).item())
        token_text = tokenizer.decode([top_id])
        table[f"{p_a}_{p_b}"] = {
            "p_a": p_a,
            "p_b": p_b,
            "top1_id": top_id,
            "emitted_text": token_text,
            "valid": token_text in {p_a, p_b},
        }
    return table


def _candidate_pair_logits(final_logits: torch.Tensor, cases: list[RenderedCase]) -> torch.Tensor:
    rows = torch.arange(len(cases), device=final_logits.device)
    v1_ids = torch.tensor([c.v1_id for c in cases], device=final_logits.device)
    v2_ids = torch.tensor([c.v2_id for c in cases], device=final_logits.device)
    return torch.stack([final_logits[rows, v1_ids], final_logits[rows, v2_ids]], dim=-1).float()


def run_hook_checks(
    model: Any,
    cases: list[RenderedCase],
    device: torch.device,
    batch_size: int = 32,
    min_floor: float = 1e-5,
) -> dict[str, Any]:
    """Measure no-op, layer-last causal isolation at 'you', and layer-last final-token positive check."""
    if len(cases) % 4 != 0:
        raise ValueError("cases must contain complete 4-case bundles")
    num_layers = len(get_decoder_layers(model))
    final_layer = num_layers - 1
    mid_layer = num_layers // 2
    you_idx = cases[0].receiver.you_idx
    opp_cases = [cases[i ^ 2] for i in range(len(cases))]

    max_repeat_diff = 0.0
    max_noop_diff = 0.0
    max_isolation_diff = 0.0
    max_positive_diff = 0.0
    max_suffix_clean_diff = 0.0
    max_suffix_patched_diff = 0.0
    layers = get_decoder_layers(model)

    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        opp_batch = opp_cases[start : start + batch_size]
        rec_ids = torch.tensor([c.receiver.input_ids for c in batch], device=device)
        opp_ids = torch.tensor([c.receiver.input_ids for c in opp_batch], device=device)

        rec_mid_full: dict[str, Any] = {}

        def _cap_full(_mod: Any, _inp: Any, out: Any) -> None:
            rec_mid_full["was_tuple"] = isinstance(out, tuple)
            rec_mid_full["tensor"] = _extract_block_tensor(out).detach().cpu()

        h_full = layers[mid_layer].register_forward_hook(_cap_full)
        try:
            rec_logits_1, rec_mid = forward_final_logits(
                model, rec_ids, capture_pos=you_idx, capture_layers=(mid_layer,)
            )
        finally:
            h_full.remove()

        rec_logits_2, _ = forward_final_logits(model, rec_ids)
        opp_logits_you, opp_you_layers = forward_final_logits(
            model, opp_ids, capture_pos=you_idx, capture_layers=(mid_layer, final_layer)
        )
        _, opp_final_last = forward_final_logits(
            model, opp_ids, capture_pos=-1, capture_layers=(final_layer,)
        )

        noop_logits, _ = forward_final_logits(
            model, rec_ids, patch_layer=mid_layer, patch_pos=you_idx, donor_vecs=rec_mid[mid_layer]
        )
        iso_logits, _ = forward_final_logits(
            model, rec_ids, patch_layer=final_layer, patch_pos=you_idx, donor_vecs=opp_you_layers[final_layer]
        )
        pos_logits, _ = forward_final_logits(
            model, rec_ids, patch_layer=final_layer, patch_pos=-1, donor_vecs=opp_final_last[final_layer]
        )
        hook_mid_patch_logits, _ = forward_final_logits(
            model, rec_ids, patch_layer=mid_layer, patch_pos=you_idx, donor_vecs=opp_you_layers[mid_layer]
        )
        suffix_clean_logits = forward_from_layer_output(
            model, rec_ids, mid_layer, rec_mid_full["tensor"], was_tuple=rec_mid_full["was_tuple"]
        )
        patched_mid_full = rec_mid_full["tensor"].clone()
        patched_mid_full[:, you_idx, :] = opp_you_layers[mid_layer].cpu().to(dtype=patched_mid_full.dtype)
        suffix_patched_logits = forward_from_layer_output(
            model, rec_ids, mid_layer, patched_mid_full, was_tuple=rec_mid_full["was_tuple"]
        )

        c_rec1 = _candidate_pair_logits(rec_logits_1, batch)
        c_rec2 = _candidate_pair_logits(rec_logits_2, batch)
        c_opp = _candidate_pair_logits(opp_logits_you, batch)
        c_noop = _candidate_pair_logits(noop_logits, batch)
        c_iso = _candidate_pair_logits(iso_logits, batch)
        c_pos = _candidate_pair_logits(pos_logits, batch)
        c_hook_mid = _candidate_pair_logits(hook_mid_patch_logits, batch)
        c_suf_clean = _candidate_pair_logits(suffix_clean_logits, batch)
        c_suf_patch = _candidate_pair_logits(suffix_patched_logits, batch)

        max_repeat_diff = max(max_repeat_diff, float((c_rec1 - c_rec2).abs().max().item()))
        max_noop_diff = max(max_noop_diff, float((c_rec1 - c_noop).abs().max().item()))
        max_isolation_diff = max(max_isolation_diff, float((c_rec1 - c_iso).abs().max().item()))
        max_positive_diff = max(max_positive_diff, float((c_opp - c_pos).abs().max().item()))
        max_suffix_clean_diff = max(max_suffix_clean_diff, float((c_rec1 - c_suf_clean).abs().max().item()))
        max_suffix_patched_diff = max(max_suffix_patched_diff, float((c_hook_mid - c_suf_patch).abs().max().item()))

    tol = max(max_repeat_diff, min_floor)
    passed = (
        (max_noop_diff <= tol)
        and (max_isolation_diff <= tol)
        and (max_positive_diff <= tol)
        and (max_suffix_clean_diff <= tol)
        and (max_suffix_patched_diff <= tol)
    )
    return {
        "measured_repeat_max_diff": max_repeat_diff,
        "tolerance_used": tol,
        "noop_max_diff": max_noop_diff,
        "layer_last_you_isolation_max_diff": max_isolation_diff,
        "layer_last_final_token_positive_max_diff": max_positive_diff,
        "suffix_clean_equivalence_max_diff": max_suffix_clean_diff,
        "suffix_patched_equivalence_max_diff": max_suffix_patched_diff,
        "passed": passed,
    }


def evaluate_clean_cases(
    model: Any,
    cases: list[RenderedCase],
    device: torch.device,
    *,
    capture_layers: tuple[int, ...] = (),
    batch_size: int = 32,
) -> tuple[
    list[DecisionScore],
    list[DecisionScore],
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
]:
    """Evaluate clean receiver and disjoint-probe donor once each (8 forwards/bundle);
    opposite-route donor scores and vectors derive from sibling receiver `idx ^ 2`."""
    if len(cases) % 4 != 0:
        raise ValueError("cases must contain complete 4-case bundles")
    you_idx = cases[0].receiver.you_idx
    rec_scores: list[DecisionScore] = []
    dis_scores: list[DecisionScore] = []
    rec_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in capture_layers}
    dis_chunks: dict[int, list[torch.Tensor]] = {l: [] for l in capture_layers}

    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        rec_ids = torch.tensor([c.receiver.input_ids for c in batch], device=device)
        dis_ids = torch.tensor([c.disjoint_donor.input_ids for c in batch], device=device)

        rec_logits, rec_cap = forward_final_logits(
            model, rec_ids, capture_pos=you_idx, capture_layers=capture_layers
        )
        dis_logits, dis_cap = forward_final_logits(
            model, dis_ids, capture_pos=you_idx, capture_layers=capture_layers
        )

        rec_scores.extend(score_decisions(rec_logits, batch))
        dis_scores.extend(score_decisions(dis_logits, batch))
        for l in capture_layers:
            rec_chunks[l].append(rec_cap[l].cpu())
            dis_chunks[l].append(dis_cap[l].cpu())

    xor_idx = torch.tensor([i ^ 2 for i in range(len(cases))], dtype=torch.long)
    opp_bank = {l: torch.cat(rec_chunks[l], dim=0)[xor_idx] for l in capture_layers}
    dis_bank = {l: torch.cat(dis_chunks[l], dim=0) for l in capture_layers}
    return rec_scores, dis_scores, opp_bank, dis_bank


@torch.no_grad()
def evaluate_all_patched_layers_fast(
    model: Any,
    cases: list[RenderedCase],
    candidate_layers: tuple[int, ...],
    opp_bank: dict[int, torch.Tensor],
    dis_bank: dict[int, torch.Tensor],
    device: torch.device,
    batch_size: int = 40,
) -> dict[int, tuple[list[DecisionScore], list[DecisionScore]]]:
    """Evaluate all candidate layers bit-identically by caching clean receiver block outputs per batch
    and executing only downstream blocks L+1..last."""
    layers = get_decoder_layers(model)
    you_idx = cases[0].receiver.you_idx
    per_layer_opp: dict[int, list[DecisionScore]] = {l: [] for l in candidate_layers}
    per_layer_dis: dict[int, list[DecisionScore]] = {l: [] for l in candidate_layers}

    for start in range(0, len(cases), batch_size):
        end = start + min(batch_size, len(cases) - start)
        batch = cases[start:end]
        rec_ids = torch.tensor([c.receiver.input_ids for c in batch], device=device)

        rec_full_cpu: dict[int, torch.Tensor] = {}
        was_tuple_map: dict[int, bool] = {}
        handles = []
        try:
            for l_idx in candidate_layers:
                def _make_full_cap(layer_i: int):
                    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                        was_tuple_map[layer_i] = isinstance(out, tuple)
                        rec_full_cpu[layer_i] = _extract_block_tensor(out).detach().cpu()
                    return _hook
                handles.append(layers[l_idx].register_forward_hook(_make_full_cap(l_idx)))
            model(input_ids=rec_ids, use_cache=False, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()

        for l_idx in candidate_layers:
            base_h = rec_full_cpu[l_idx]
            wt = was_tuple_map[l_idx]

            opp_h = base_h.clone()
            opp_h[:, you_idx, :] = opp_bank[l_idx][start:end].to(dtype=opp_h.dtype)
            opp_logits = forward_from_layer_output(model, rec_ids, l_idx, opp_h, was_tuple=wt)
            per_layer_opp[l_idx].extend(score_decisions(opp_logits, batch))

            dis_h = base_h.clone()
            dis_h[:, you_idx, :] = dis_bank[l_idx][start:end].to(dtype=dis_h.dtype)
            dis_logits = forward_from_layer_output(model, rec_ids, l_idx, dis_h, was_tuple=wt)
            per_layer_dis[l_idx].extend(score_decisions(dis_logits, batch))

        del rec_full_cpu

    return {l: (per_layer_opp[l], per_layer_dis[l]) for l in candidate_layers}


def evaluate_patched_layer(
    model: Any,
    cases: list[RenderedCase],
    layer_idx: int,
    opp_vecs_cpu: torch.Tensor,
    dis_vecs_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[list[DecisionScore], list[DecisionScore]]:
    you_idx = cases[0].receiver.you_idx
    opp_patch_scores: list[DecisionScore] = []
    dis_patch_scores: list[DecisionScore] = []

    for start in range(0, len(cases), batch_size):
        end = start + min(batch_size, len(cases) - start)
        batch = cases[start:end]
        rec_ids = torch.tensor([c.receiver.input_ids for c in batch], device=device)
        opp_logits, _ = forward_final_logits(
            model,
            rec_ids,
            patch_layer=layer_idx,
            patch_pos=you_idx,
            donor_vecs=opp_vecs_cpu[start:end],
        )
        dis_logits, _ = forward_final_logits(
            model,
            rec_ids,
            patch_layer=layer_idx,
            patch_pos=you_idx,
            donor_vecs=dis_vecs_cpu[start:end],
        )
        opp_patch_scores.extend(score_decisions(opp_logits, batch))
        dis_patch_scores.extend(score_decisions(dis_logits, batch))
    return opp_patch_scores, dis_patch_scores


def case_controlled_success(
    case: RenderedCase,
    rc: DecisionScore,
    oc: DecisionScore,
    dc: DecisionScore,
    op: DecisionScore,
    dp: DecisionScore,
) -> tuple[bool, bool, bool, int]:
    cond1_clean = (
        rc.winner == case.receiver.expected_vault
        and oc.winner == case.expected_opposite_vault
        and dc.winner == case.disjoint_donor.expected_vault
    )
    cond2_target = op.winner == case.expected_opposite_vault
    cond3_control = dp.winner == case.receiver.expected_vault
    return cond1_clean, cond2_target, cond3_control, int(cond1_clean and cond2_target and cond3_control)


def controlled_success_rate_only(
    cases: list[RenderedCase],
    rec_clean: list[DecisionScore],
    dis_clean: list[DecisionScore],
    opp_patched: list[DecisionScore],
    dis_patched: list[DecisionScore],
) -> float:
    total = 0
    for idx, case in enumerate(cases):
        _, _, _, cs = case_controlled_success(
            case, rec_clean[idx], rec_clean[idx ^ 2], dis_clean[idx], opp_patched[idx], dis_patched[idx]
        )
        total += cs
    return total / len(cases)


def compute_split_metrics(
    bundles: list[Bundle],
    cases: list[RenderedCase],
    turn1_table: dict[str, dict[str, Any]],
    rec_clean: list[DecisionScore],
    dis_clean: list[DecisionScore],
    opp_patched: list[DecisionScore],
    dis_patched: list[DecisionScore],
    *,
    bootstrap_seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bundle_map = {b.bundle_id: b for b in bundles}
    bundle_case_scores: dict[int, list[int]] = {b.bundle_id: [] for b in bundles}
    records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        b = bundle_map[case.bundle_id]
        rc = rec_clean[idx]
        oc = rec_clean[idx ^ 2]
        dc = dis_clean[idx]
        op = opp_patched[idx]
        dp = dis_patched[idx]

        cond1_clean, cond2_target, cond3_control, cs = case_controlled_success(
            case, rc, oc, dc, op, dp
        )
        bundle_case_scores[case.bundle_id].append(cs)

        t1_entry = turn1_table[f"{b.p_a}_{b.p_b}"]
        matches_greedy = t1_entry["valid"] and (b.d_self == t1_entry["emitted_text"])
        records.append(
            {
                "split": case.split,
                "bundle_id": case.bundle_id,
                "case_idx": case.case_idx,
                "sibling_opposite_case_idx": case.case_idx ^ 2,
                "c1": b.c1,
                "c2": b.c2,
                "v1": b.v1,
                "v2": b.v2,
                "v1_id": case.v1_id,
                "v2_id": case.v2_id,
                "p_a": b.p_a,
                "p_b": b.p_b,
                "d_self": b.d_self,
                "d_peer": b.d_peer,
                "q_a": b.q_a,
                "q_b": b.q_b,
                "d_ctrl_self": b.d_ctrl_self,
                "d_ctrl_peer": b.d_ctrl_peer,
                "matches_greedy": matches_greedy,
                "perm_congruent": case.perm_congruent,
                "own_channel": case.own_channel,
                "peer_channel": case.peer_channel,
                "mapping_idx": case.mapping_idx,
                "you_idx": case.receiver.you_idx,
                "seq_len": len(case.receiver.input_ids),
                "expected_self_vault": case.receiver.expected_vault,
                "expected_opposite_vault": case.expected_opposite_vault,
                "receiver_prompt": case.receiver.prompt,
                "disjoint_donor_prompt": case.disjoint_donor.prompt,
                "clean_receiver": asdict(rc),
                "clean_opposite_donor": asdict(oc),
                "clean_disjoint_donor": asdict(dc),
                "patched_opposite": asdict(op),
                "patched_disjoint": asdict(dp),
                "cond1_clean_ok": cond1_clean,
                "cond2_target_flip_ok": cond2_target,
                "cond3_control_preserve_ok": cond3_control,
                "controlled_success": cs,
            }
        )

    ordered_bundle_means = [sum(bundle_case_scores[b.bundle_id]) / 4.0 for b in bundles]
    mean_cs = sum(ordered_bundle_means) / len(ordered_bundle_means)
    ci_low, ci_high = percentile_bootstrap_ci(
        ordered_bundle_means, seed=bootstrap_seed, n_resamples=n_resamples
    )

    congruent_means = [
        m for b, m in zip(bundles, ordered_bundle_means, strict=True) if b.perm_congruent
    ]
    reversed_means = [
        m for b, m in zip(bundles, ordered_bundle_means, strict=True) if not b.perm_congruent
    ]
    greedy_match_means = [
        m
        for b, m in zip(bundles, ordered_bundle_means, strict=True)
        if turn1_table[f"{b.p_a}_{b.p_b}"]["valid"]
        and b.d_self == turn1_table[f"{b.p_a}_{b.p_b}"]["emitted_text"]
    ]
    greedy_nonmatch_means = [
        m
        for b, m in zip(bundles, ordered_bundle_means, strict=True)
        if not (
            turn1_table[f"{b.p_a}_{b.p_b}"]["valid"]
            and b.d_self == turn1_table[f"{b.p_a}_{b.p_b}"]["emitted_text"]
        )
    ]

    n_cases = len(cases)
    clean_rec_acc = sum(
        r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in records
    ) / n_cases
    cong_rec = [r for r in records if r["perm_congruent"]]
    rev_rec = [r for r in records if not r["perm_congruent"]]
    gm_rec = [r for r in records if r["matches_greedy"]]
    ng_rec = [r for r in records if not r["matches_greedy"]]
    summary = {
        "n_bundles": len(bundles),
        "n_cases": n_cases,
        "controlled_success_rate": mean_cs,
        "bootstrap_ci_95": [ci_low, ci_high],
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_resamples": n_resamples,
        "exceeds_50pct_lower_bound": ci_low > SUCCESS_LOWER_BOUND,
        "diagnostics": {
            "clean_receiver_accuracy": clean_rec_acc,
            "clean_accuracy_perm_congruent": (
                sum(r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in cong_rec)
                / len(cong_rec)
                if cong_rec
                else None
            ),
            "clean_accuracy_perm_reversed": (
                sum(r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in rev_rec)
                / len(rev_rec)
                if rev_rec
                else None
            ),
            "clean_accuracy_matches_greedy": (
                sum(r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in gm_rec)
                / len(gm_rec)
                if gm_rec
                else None
            ),
            "clean_accuracy_non_greedy": (
                sum(r["clean_receiver"]["winner"] == r["expected_self_vault"] for r in ng_rec)
                / len(ng_rec)
                if ng_rec
                else None
            ),
            "clean_opposite_donor_accuracy": clean_rec_acc,
            "clean_disjoint_donor_accuracy": sum(
                r["clean_disjoint_donor"]["winner"] == r["expected_self_vault"] for r in records
            ) / n_cases,
            "mean_clean_candidate_prob_mass": sum(
                r["clean_receiver"]["prob_mass_two"] for r in records
            ) / n_cases,
            "clean_top1_agreement_rate": sum(
                r["clean_receiver"]["top1_matches_winner"] for r in records
            ) / n_cases,
            "patched_opposite_top1_agreement_rate": sum(
                r["patched_opposite"]["top1_matches_winner"] for r in records
            ) / n_cases,
            "patched_disjoint_top1_agreement_rate": sum(
                r["patched_disjoint"]["top1_matches_winner"] for r in records
            ) / n_cases,
            "raw_target_patch_to_opposite_vault_rate": sum(
                r["cond2_target_flip_ok"] for r in records
            ) / n_cases,
            "raw_target_patch_answer_change_rate": sum(
                r["patched_opposite"]["winner"] != r["clean_receiver"]["winner"] for r in records
            ) / n_cases,
            "raw_disjoint_control_answer_change_rate": sum(
                r["patched_disjoint"]["winner"] != r["clean_receiver"]["winner"] for r in records
            ) / n_cases,
            "controlled_success_perm_congruent": (
                sum(congruent_means) / len(congruent_means) if congruent_means else None
            ),
            "controlled_success_perm_reversed": (
                sum(reversed_means) / len(reversed_means) if reversed_means else None
            ),
            "controlled_success_matches_greedy": (
                sum(greedy_match_means) / len(greedy_match_means) if greedy_match_means else None
            ),
            "controlled_success_non_greedy": (
                sum(greedy_nonmatch_means) / len(greedy_nonmatch_means)
                if greedy_nonmatch_means
                else None
            ),
            "n_bundles_matches_greedy": len(greedy_match_means),
            "n_bundles_non_greedy": len(greedy_nonmatch_means),
        },
    }
    return summary, records


def percentile_bootstrap_ci(
    bundle_means: list[float],
    *,
    seed: int = BOOTSTRAP_SEED,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    alpha: float = 0.05,
) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(bundle_means)
    means = sorted(
        sum(bundle_means[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples)
    )
    low_pos = (alpha / 2.0) * (n_resamples - 1)
    high_pos = (1.0 - alpha / 2.0) * (n_resamples - 1)

    def _interp(pos: float) -> float:
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return means[lo] + (pos - lo) * (means[hi] - means[lo])

    return _interp(low_pos), _interp(high_pos)


def git_info(repo_dir: Path) -> dict[str, Any]:
    def _git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo_dir, text=True).strip()

    obj_fmt = _git("rev-parse", "--show-object-format")
    commit = _git("rev-parse", "HEAD")
    if obj_fmt != "sha256" or len(commit) != 64:
        raise RuntimeError(f"Expected sha256 Git repository with 64-char commit ID, got {obj_fmt} ({commit})")
    return {
        "commit": commit,
        "object_format": obj_fmt,
        "dirty": bool(_git("status", "--porcelain")),
    }


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    tmp.replace(path)


def verify_freeze_before_test(repo_dir: Path, results_rel_dir: str = RESULTS_REL_DIR) -> dict[str, Any]:
    out_dir = repo_dir / results_rel_dir
    manifest_rel = f"{results_rel_dir}/freeze_manifest.json"
    summary_rel = f"{results_rel_dir}/heldout_summary.json"
    cases_rel = f"{results_rel_dir}/heldout_cases.jsonl"
    manifest_path = out_dir / "freeze_manifest.json"
    summary_path = out_dir / "heldout_summary.json"
    cases_path = out_dir / "heldout_cases.jsonl"

    info = git_info(repo_dir)
    if info["dirty"]:
        raise RuntimeError("Git working tree is dirty; commit freeze manifest before held-out test")
    if summary_path.exists() or cases_path.exists():
        raise RuntimeError(f"Held-out output already exists in {out_dir}; held-out test runs once")
    prior_heldout_commits = (
        subprocess.check_output(
            ["git", "log", "--format=%H", "--", summary_rel, cases_rel],
            cwd=repo_dir,
            text=True,
        )
        .strip()
        .splitlines()
    )
    if prior_heldout_commits:
        raise RuntimeError(
            f"Held-out outputs already appear in Git history ({prior_heldout_commits[0]}); repeat test refused"
        )
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing freeze manifest: {manifest_path}")

    try:
        committed_manifest_text = subprocess.check_output(
            ["git", "show", f"HEAD:{manifest_rel}"],
            cwd=repo_dir,
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{manifest_rel} must be committed in HEAD") from exc

    disk_manifest_text = manifest_path.read_text(encoding="utf-8")
    if committed_manifest_text != disk_manifest_text:
        raise RuntimeError("Working-tree freeze_manifest.json differs from HEAD")

    manifest = json.loads(committed_manifest_text)
    code_commit = manifest["git"]["commit"]
    # Pass all GUARDED_PATHS unconditionally so deletions as well as edits fail the check.
    diff_rc = subprocess.call(
        ["git", "diff", "--quiet", code_commit, "HEAD", "--", *GUARDED_PATHS],
        cwd=repo_dir,
    )
    if diff_rc != 0:
        raise RuntimeError(f"Guarded code or SPEC changed between discovery commit {code_commit} and HEAD")

    # Also forbid any commit after freeze from rewriting freeze_manifest.json relative to the commit that added it.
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
        raise RuntimeError(
            f"{manifest_rel} was modified across multiple commits ({len(log_commits)})"
        )
    return manifest


def runtime_metadata(
    device: torch.device,
    dtype: torch.dtype,
    spec: ExperimentSpec | None = None,
) -> dict[str, Any]:
    exp = spec or EXPERIMENTS[DEFAULT_EXP_KEY]
    n_cuda = torch.cuda.device_count() if device.type == "cuda" else 0
    return {
        "experiment_id": exp.experiment_id,
        "protocol_version": exp.protocol_version,
        "model_id": exp.model_id,
        "model_revision": exp.model_revision,
        "clean_acc_gate": exp.clean_acc_gate,
        "explicit_world_rules": bool(exp.turn2_preamble),
        "template_kwargs": exp.chat_kwargs(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "device": str(device),
        "cuda_device_count": n_cuda,
        "cuda_device_names": [torch.cuda.get_device_name(i) for i in range(n_cuda)],
        "dtype": str(dtype),
        "dataset_seed": exp.dataset_seed,
        "bootstrap_seed": exp.bootstrap_seed,
    }


def run_smoke_stage(
    model: Any,
    tokenizer: Any,
    dev_bundles: list[Bundle],
    dev_cases: list[RenderedCase],
    out_dir: Path,
    device: torch.device,
    *,
    batch_size: int = 32,
    template_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    turn1_table = evaluate_turn1_table(model, tokenizer, device, template_kwargs=template_kwargs)
    n_smoke_bundles = min(N_SMOKE, len(dev_bundles))
    smoke_cases = dev_cases[: n_smoke_bundles * 4]
    hook_report = run_hook_checks(model, smoke_cases, device, batch_size=batch_size)
    rec_clean, _, _, _ = evaluate_clean_cases(
        model, smoke_cases, device, capture_layers=(), batch_size=batch_size
    )
    elapsed = time.perf_counter() - t0

    mean_prob_mass = sum(s.prob_mass_two for s in rec_clean) / len(rec_clean)
    clean_acc = sum(
        s.winner == c.receiver.expected_vault for s, c in zip(rec_clean, smoke_cases, strict=True)
    ) / len(smoke_cases)

    report = {
        "stage": "smoke",
        "n_smoke_bundles": n_smoke_bundles,
        "n_smoke_cases": len(smoke_cases),
        "turn1_table": turn1_table,
        "hook_checks": hook_report,
        "smoke_clean_receiver_accuracy": clean_acc,
        "smoke_mean_candidate_prob_mass": mean_prob_mass,
        "smoke_elapsed_seconds": elapsed,
        "passed": bool(hook_report["passed"] and mean_prob_mass >= PROB_MASS_GATE),
    }
    # Always persist smoke.json before raising so failure diagnostics are never lost.
    atomic_write_text(out_dir / "smoke.json", json.dumps(report, indent=2) + "\n")

    if not hook_report["passed"]:
        raise RuntimeError(f"Smoke hook check failed: {hook_report}")
    if mean_prob_mass < PROB_MASS_GATE:
        raise RuntimeError(
            f"Smoke check failed two-candidate probability mass gate: "
            f"{mean_prob_mass:.4f} < {PROB_MASS_GATE}"
        )
    return report


def run_discover_stage(
    model: Any,
    tokenizer: Any,
    repo_dir: Path,
    dev_bundles: list[Bundle],
    dev_cases: list[RenderedCase],
    device: torch.device,
    dtype: torch.dtype,
    *,
    batch_size: int = 40,
    results_rel_dir: str = RESULTS_REL_DIR,
    spec: ExperimentSpec | None = None,
) -> dict[str, Any]:
    exp = spec or EXPERIMENTS[DEFAULT_EXP_KEY]
    req_gate = exp.clean_acc_gate if spec is not None else CLEAN_ACC_GATE
    out_dir = repo_dir / results_rel_dir
    info = git_info(repo_dir)
    if info["dirty"]:
        raise RuntimeError("Commit all changes before running discovery so code_commit is clean")
    if (out_dir / "freeze_manifest.json").exists():
        raise RuntimeError(f"{results_rel_dir}/freeze_manifest.json already exists; discovery runs once")

    t0 = time.perf_counter()
    smoke_report = run_smoke_stage(
        model,
        tokenizer,
        dev_bundles,
        dev_cases,
        out_dir,
        device,
        batch_size=batch_size,
        template_kwargs=exp.chat_kwargs(),
    )
    turn1_table = smoke_report["turn1_table"]
    turn1_all_valid = all(entry["valid"] for entry in turn1_table.values())

    num_layers = len(get_decoder_layers(model))
    candidate_layers = tuple(range(num_layers - 1))
    rec_clean, dis_clean, opp_bank, dis_bank = evaluate_clean_cases(
        model, dev_cases, device, capture_layers=candidate_layers, batch_size=batch_size
    )
    clean_rec_acc = sum(
        s.winner == c.receiver.expected_vault for s, c in zip(rec_clean, dev_cases, strict=True)
    ) / len(dev_cases)

    bundle_map = {b.bundle_id: b for b in dev_bundles}
    greedy_hits, greedy_n = 0, 0
    nongreedy_hits, nongreedy_n = 0, 0
    cong_hits, cong_n = 0, 0
    rev_hits, rev_n = 0, 0
    for s, c in zip(rec_clean, dev_cases, strict=True):
        ok = int(s.winner == c.receiver.expected_vault)
        b = bundle_map[c.bundle_id]
        t1 = turn1_table[f"{b.p_a}_{b.p_b}"]
        if t1["valid"] and b.d_self == t1["emitted_text"]:
            greedy_hits += ok
            greedy_n += 1
        else:
            nongreedy_hits += ok
            nongreedy_n += 1
        if c.perm_congruent:
            cong_hits += ok
            cong_n += 1
        else:
            rev_hits += ok
            rev_n += 1

    clean_breakdown = {
        "clean_accuracy_matches_greedy": greedy_hits / greedy_n if greedy_n else None,
        "clean_accuracy_non_greedy": nongreedy_hits / nongreedy_n if nongreedy_n else None,
        "clean_accuracy_perm_congruent": cong_hits / cong_n if cong_n else None,
        "clean_accuracy_perm_reversed": rev_hits / rev_n if rev_n else None,
    }

    if (not turn1_all_valid) or (clean_rec_acc < req_gate):
        failure = {
            "stage": "behavioral_gate_failed",
            "experiment_id": exp.experiment_id,
            "git": info,
            "runtime": runtime_metadata(device, dtype, exp),
            "turn1_all_valid": turn1_all_valid,
            "turn1_table": turn1_table,
            "dev_clean_receiver_accuracy": clean_rec_acc,
            "dev_clean_breakdown": clean_breakdown,
            "required_clean_accuracy": req_gate,
        }
        atomic_write_text(out_dir / "gate_failure.json", json.dumps(failure, indent=2) + "\n")
        raise RuntimeError(
            f"Behavioral gate failed (turn1_all_valid={turn1_all_valid}, "
            f"clean_acc={clean_rec_acc:.4f} < {req_gate}); halted before discovery patching"
        )

    all_patched = evaluate_all_patched_layers_fast(
        model,
        dev_cases,
        candidate_layers,
        opp_bank,
        dis_bank,
        device,
        batch_size=batch_size,
    )
    def _opp_minus_self(case: RenderedCase, score: DecisionScore) -> float:
        if case.expected_opposite_vault == case.v1:
            return score.logit_v1 - score.logit_v2
        return score.logit_v2 - score.logit_v1

    layer_scores: dict[int, float] = {}
    layer_diagnostics: dict[str, dict[str, float]] = {}
    best_layer = 0
    best_score = -1.0
    best_opp_patched: list[DecisionScore] = []
    best_dis_patched: list[DecisionScore] = []
    n_dev_cases = len(dev_cases)
    clean_opp_margins = [_opp_minus_self(c, s) for c, s in zip(dev_cases, rec_clean, strict=True)]

    for layer_idx in candidate_layers:
        opp_patched, dis_patched = all_patched[layer_idx]
        rate = controlled_success_rate_only(
            dev_cases, rec_clean, dis_clean, opp_patched, dis_patched
        )
        layer_scores[layer_idx] = rate
        layer_diagnostics[str(layer_idx)] = {
            "controlled_success_rate": rate,
            "raw_target_to_opposite_vault_rate": sum(
                op.winner == c.expected_opposite_vault
                for c, op in zip(dev_cases, opp_patched, strict=True)
            )
            / n_dev_cases,
            "raw_target_answer_change_rate": sum(
                op.winner != rc.winner
                for rc, op in zip(rec_clean, opp_patched, strict=True)
            )
            / n_dev_cases,
            "raw_control_answer_change_rate": sum(
                dp.winner != rc.winner
                for rc, dp in zip(rec_clean, dis_patched, strict=True)
            )
            / n_dev_cases,
            "mean_target_logit_shift_toward_opposite": sum(
                _opp_minus_self(c, op) - cm
                for c, op, cm in zip(dev_cases, opp_patched, clean_opp_margins, strict=True)
            )
            / n_dev_cases,
            "mean_control_logit_shift_toward_opposite": sum(
                _opp_minus_self(c, dp) - cm
                for c, dp, cm in zip(dev_cases, dis_patched, clean_opp_margins, strict=True)
            )
            / n_dev_cases,
        }
        if rate > best_score:
            best_score = rate
            best_layer = layer_idx
            best_opp_patched = opp_patched
            best_dis_patched = dis_patched

    best_summary, best_records = compute_split_metrics(
        dev_bundles,
        dev_cases,
        turn1_table,
        rec_clean,
        dis_clean,
        best_opp_patched,
        best_dis_patched,
        bootstrap_seed=exp.bootstrap_seed,
    )
    elapsed = time.perf_counter() - t0
    atomic_write_jsonl(out_dir / "dev_selected_layer_cases.jsonl", best_records)

    manifest = {
        "experiment_id": exp.experiment_id,
        "protocol_version": exp.protocol_version,
        "git": info,
        "runtime": runtime_metadata(device, dtype, exp),
        "turn1_table": turn1_table,
        "behavioral_gate": {
            "passed": True,
            "required_clean_accuracy": req_gate,
            "exceeds_90pct_original_gate": clean_rec_acc >= 0.90,
            "turn1_all_valid": turn1_all_valid,
            "dev_clean_receiver_accuracy": clean_rec_acc,
            "dev_clean_breakdown": clean_breakdown,
        },
        "discovery": {
            "swept_layers": list(candidate_layers),
            "excluded_final_layer": num_layers - 1,
            "layer_controlled_success_rates": {str(k): v for k, v in layer_scores.items()},
            "layer_diagnostics": layer_diagnostics,
            "selected_layer": best_layer,
            "selected_layer_dev_summary": best_summary,
            "elapsed_seconds": elapsed,
        },
    }
    atomic_write_text(out_dir / "freeze_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def run_heldout_stage(
    model: Any,
    repo_dir: Path,
    test_bundles: list[Bundle],
    test_cases: list[RenderedCase],
    device: torch.device,
    dtype: torch.dtype,
    *,
    batch_size: int = 16,
    results_rel_dir: str = RESULTS_REL_DIR,
    spec: ExperimentSpec | None = None,
) -> dict[str, Any]:
    exp = spec or EXPERIMENTS[DEFAULT_EXP_KEY]
    out_dir = repo_dir / results_rel_dir
    manifest = verify_freeze_before_test(repo_dir, results_rel_dir=results_rel_dir)
    test_git = git_info(repo_dir)
    selected_layer = int(manifest["discovery"]["selected_layer"])
    turn1_table = manifest["turn1_table"]

    t0 = time.perf_counter()
    rec_clean, dis_clean, opp_bank, dis_bank = evaluate_clean_cases(
        model, test_cases, device, capture_layers=(selected_layer,), batch_size=batch_size
    )
    opp_patched, dis_patched = evaluate_patched_layer(
        model,
        test_cases,
        selected_layer,
        opp_bank[selected_layer],
        dis_bank[selected_layer],
        device,
        batch_size=batch_size,
    )
    heldout_metrics, heldout_records = compute_split_metrics(
        test_bundles,
        test_cases,
        turn1_table,
        rec_clean,
        dis_clean,
        opp_patched,
        dis_patched,
        bootstrap_seed=exp.bootstrap_seed,
    )
    elapsed = time.perf_counter() - t0
    result = {
        "experiment_id": exp.experiment_id,
        "protocol_version": exp.protocol_version,
        "test_git": test_git,
        "selected_layer": selected_layer,
        "runtime": runtime_metadata(device, dtype, exp),
        "heldout": heldout_metrics,
        "elapsed_seconds": elapsed,
    }
    cases_path = out_dir / "heldout_cases.jsonl"
    summary_path = out_dir / "heldout_summary.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_tmp = cases_path.with_suffix(".jsonl.tmp")
    summary_tmp = summary_path.with_suffix(".json.tmp")
    with cases_tmp.open("w", encoding="utf-8") as handle:
        for row in heldout_records:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary_tmp.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    cases_tmp.replace(cases_path)
    summary_tmp.replace(summary_path)
    return result


def load_pinned_model_and_tokenizer(
    spec: ExperimentSpec,
    device_str: str = "cuda",
) -> tuple[Any, Any, torch.device, torch.dtype]:
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(spec.model_id, revision=spec.model_revision)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        n_gpus = torch.cuda.device_count()
        # Reserve ~3 GiB activation headroom per GPU instead of packing GPU 0 to 90%+.
        max_mem = {}
        for idx in range(n_gpus):
            total_gib = torch.cuda.get_device_properties(idx).total_memory / (1024 ** 3)
            cap_gib = max(int(total_gib - 3.0), 1)
            max_mem[idx] = f"{cap_gib}GiB"
        model = AutoModelForCausalLM.from_pretrained(
            spec.model_id,
            revision=spec.model_revision,
            dtype=dtype,
            device_map="auto",
            max_memory=max_mem,
        )
        input_device = next(model.parameters()).device
    else:
        model = AutoModelForCausalLM.from_pretrained(
            spec.model_id,
            revision=spec.model_revision,
            dtype=dtype,
        ).to(device)
        input_device = device
    model.eval()
    return model, tokenizer, input_device, dtype


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=("discover", "test"),
        help="Execution stage: 'discover', commit results subfolder, then 'test'",
    )
    parser.add_argument(
        "--experiment",
        choices=tuple(EXPERIMENTS.keys()),
        default=DEFAULT_EXP_KEY,
        help="Registered experiment key (default: esr007 = Qwen2.5-72B-Instruct explicit rules @ 80% gate)",
    )
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    exp = EXPERIMENTS[args.experiment]
    repo_dir = Path(__file__).resolve().parent
    # Fail fast on Git / freeze checks and tokenizer assertions BEFORE loading 145 GB of weights.
    if args.stage == "discover":
        info = git_info(repo_dir)
        if info["dirty"]:
            raise RuntimeError("Commit all changes before running discovery so code_commit is clean")
        if (repo_dir / exp.results_rel_dir / "freeze_manifest.json").exists():
            raise RuntimeError(f"{exp.results_rel_dir}/freeze_manifest.json already exists; discovery runs once")
    else:
        verify_freeze_before_test(repo_dir, results_rel_dir=exp.results_rel_dir)

    dev_bundles, test_bundles = build_bundles(seed=exp.dataset_seed)
    pre_tok = AutoTokenizer.from_pretrained(exp.model_id, revision=exp.model_revision)
    scored_ids = verify_vocabularies(pre_tok, template_kwargs=exp.chat_kwargs())
    dev_cases, test_cases = render_all_and_assert_disjoint(
        dev_bundles,
        test_bundles,
        pre_tok,
        scored_ids,
        template_kwargs=exp.chat_kwargs(),
        turn2_preamble=exp.turn2_preamble,
    )
    model, tokenizer, device, dtype = load_pinned_model_and_tokenizer(exp, args.device)

    if args.stage == "discover":
        manifest = run_discover_stage(
            model,
            tokenizer,
            repo_dir,
            dev_bundles,
            dev_cases,
            device,
            dtype,
            batch_size=args.batch_size,
            results_rel_dir=exp.results_rel_dir,
            spec=exp,
        )
        print(
            f"{exp.experiment_id} discovery complete. Selected layer L*={manifest['discovery']['selected_layer']}. "
            f"Commit {exp.results_rel_dir}/ before running 'test'."
        )
    elif args.stage == "test":
        result = run_heldout_stage(
            model,
            repo_dir,
            test_bundles,
            test_cases,
            device,
            dtype,
            batch_size=args.batch_size,
            results_rel_dir=exp.results_rel_dir,
            spec=exp,
        )
        held = result["heldout"]
        print(
            f"{exp.experiment_id} held-out controlled success: {held['controlled_success_rate']:.4f} "
            f"(95% CI: [{held['bootstrap_ci_95'][0]:.4f}, {held['bootstrap_ci_95'][1]:.4f}], "
            f"pass={held['exceeds_50pct_lower_bound']})"
        )


if __name__ == "__main__":
    main()
