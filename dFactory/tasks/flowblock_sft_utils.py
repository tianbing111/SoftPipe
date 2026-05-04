"""FlowBlock-SFT utility functions.

Two responsibilities:

1. **Construct FlowBlock-shaped inputs and attention masks** that mirror the
   inference path in
   ``dInfer/python/dinfer/decoding/generate_uniform.py::_get_flowblock_active_attn_mask``.
2. **Provide ``oput_forward_step`` and ``flowblock_forward_step``** so the
   training entry can dispatch per-sample without copy-pasting the OPUT loop.

This module does NOT touch ``train_llada2_bd_oput.py`` -- the OPUT logic is
re-implemented here in functional form for the FlowBlock trainer's mixed-mode
batches. The original OPUT trainer keeps its own self-contained loop.
"""

from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------


def _weighted_choice(weights: Dict[Any, float]) -> Any:
    keys = list(weights.keys())
    vals = [float(weights[k]) for k in keys]
    total = sum(vals)
    if total <= 0:
        raise ValueError(f"Non-positive total weight: {weights}")
    r = random.random() * total
    acc = 0.0
    for k, v in zip(keys, vals):
        acc += v
        if r < acc:
            return k
    return keys[-1]


def sample_window_size(window_weights: Dict[int, float], max_W: int) -> int:
    """Sample W subject to W <= max_W. Falls back to max_W if all weighted
    options exceed it.
    """
    capped = {int(k): float(v) for k, v in window_weights.items() if int(k) <= max_W}
    if not capped:
        return max(2, min(max_W, 2))
    return int(_weighted_choice(capped))


def sample_state_mode(weights: Dict[str, float]) -> str:
    return str(_weighted_choice(weights))


# ---------------------------------------------------------------------------
# Attention mask construction
# ---------------------------------------------------------------------------


def build_flowblock_attn_mask(
    prompt_length: int,
    active_left: int,
    active_right: int,
    block_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Construct a 4D additive attention bias [1, 1, L, L] for FlowBlock SFT.

    Semantics mirror the inference-side
    ``_get_flowblock_active_attn_mask``: prompt+frozen-prefix is bidirectional
    within itself; the active window ``[active_left, active_right)`` is
    block-causal across active blocks (each ``block_size`` long); future
    positions cannot leak into active queries.

    Returns a tensor with 0.0 at allowed positions and ``-inf`` at masked
    positions. Allowed-attention rules (q is the query position, k the key):

    - k < active_left (any frozen / prompt key): allowed for any q.
    - q in active block i, k in active block j: allowed iff i >= j.
    - q in active, k >= active_right: NOT allowed (no leak from future).
    - q < active_left, k >= active_left: NOT allowed (frozen queries don't
      look forward; matches inference where the frozen KV does not change).
    - q >= active_right (future): allowed to attend any key (loss is masked
      at those positions, so semantics are irrelevant; we keep it permissive
      so softmax sees at least one finite value).
    """
    L = int(seq_len)
    al = int(active_left)
    ar = int(active_right)
    bs_blk = int(block_size)

    pos = torch.arange(L, device=device)
    is_frozen = pos < al                       # prompt + clean prefix
    is_active = (pos >= al) & (pos < ar)
    is_future = pos >= ar

    # Active block index relative to the window; -1 outside.
    active_blk = torch.where(
        is_active,
        (pos - al) // bs_blk,
        torch.full_like(pos, -1),
    )

    q_frozen = is_frozen[:, None]
    q_active = is_active[:, None]
    q_future = is_future[:, None]
    k_frozen = is_frozen[None, :]
    k_active = is_active[None, :]
    k_future = is_future[None, :]
    qb = active_blk[:, None]
    kb = active_blk[None, :]

    allowed = (
        (q_frozen & k_frozen)
        | (q_active & k_frozen)
        | (q_active & k_active & (qb >= kb))
        | (q_future & (k_frozen | k_active | k_future))
    )

    bias = torch.zeros((1, 1, L, L), device=device, dtype=dtype)
    bias.masked_fill_(allowed.logical_not().unsqueeze(0).unsqueeze(0), float("-inf"))
    return bias


def build_block_diffusion_mask_prototype(
    max_seq_len: int,
    block_size: int,
    dtype: torch.dtype,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Replicate ``train_llada2_bd_oput.py::block_diffusion_mask`` at training
    init for the OPUT branch. Returns a 4D additive bias [1, 1, 2L, 2L]."""

    n = int(max_seq_len)
    full = 2 * n
    q_idx = torch.arange(full)[:, None]
    kv_idx = torch.arange(full)[None, :]

    x0_q = q_idx >= n
    x0_kv = kv_idx >= n
    blk_q = torch.where(x0_q, (q_idx - n) // block_size, q_idx // block_size)
    blk_kv = torch.where(x0_kv, (kv_idx - n) // block_size, kv_idx // block_size)

    block_diagonal = (blk_q == blk_kv) & (x0_q == x0_kv)
    offset_block_causal = (blk_q > blk_kv) & x0_kv & x0_q.logical_not()
    block_causal = (blk_q >= blk_kv) & x0_kv & x0_q

    allowed = (block_diagonal | offset_block_causal | block_causal).unsqueeze(0).unsqueeze(0)
    bias = torch.zeros_like(allowed, dtype=dtype)
    bias.masked_fill_(allowed.logical_not(), float("-inf"))
    if device is not None:
        bias = bias.to(device)
    return bias


# ---------------------------------------------------------------------------
# Soft / hybrid embedding (SPD Eq. 10)
# ---------------------------------------------------------------------------


def build_hybrid_embedding(
    embedding_layer: torch.nn.Module,
    top1_ids: torch.Tensor,
    confidences: torch.Tensor,
    mask_token_id: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute SPD-style hybrid embedding with norm renormalisation.

    h_tilde = pi * E(top1) + (1 - pi) * E(mask)
    target_norm = pi * ||E(top1)|| + (1 - pi) * ||E(mask)||
    h = h_tilde / ||h_tilde|| * target_norm

    ``top1_ids`` and ``confidences`` are shape ``[bs, n]``; output shape is
    ``[bs, n, hidden]``.
    """
    e_top = embedding_layer(top1_ids)
    e_mask = embedding_layer(
        torch.full_like(top1_ids, fill_value=mask_token_id)
    )
    pi = confidences.to(e_top.dtype).unsqueeze(-1)

    tilde = pi * e_top + (1.0 - pi) * e_mask
    norm_tilde = torch.linalg.norm(tilde, dim=-1, keepdim=True).clamp_min(eps)
    norm_top = torch.linalg.norm(e_top, dim=-1, keepdim=True)
    norm_mask = torch.linalg.norm(e_mask, dim=-1, keepdim=True)
    target_norm = pi * norm_top + (1.0 - pi) * norm_mask
    return tilde / norm_tilde * target_norm


# ---------------------------------------------------------------------------
# Confidence loss (entropy on correct predictions); kept here so the trainer
# can opt in via config without depending on train_llada2_bd_with_dparallel.
# ---------------------------------------------------------------------------


def compute_confidence_loss(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Negative-log-confidence loss on positions whose top-1 already matches
    the label. Encourages correct tokens to commit earlier under the
    decoding confidence threshold without over-confidently committing wrong
    tokens. Returns mean entropy across qualifying positions, or 0 if none.
    """
    valid = labels != -100
    if not valid.any():
        return logits.new_zeros(())
    flat_logits = logits.view(-1, logits.shape[-1])
    flat_labels = labels.view(-1)
    flat_valid = valid.view(-1)

    preds = flat_logits.argmax(dim=-1)
    correct = (preds == flat_labels) & flat_valid
    if not correct.any():
        return logits.new_zeros(())

    sel_logits = flat_logits[correct]
    log_probs = F.log_softmax(sel_logits, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(dim=-1)
    return entropy.mean()


# ---------------------------------------------------------------------------
# OPUT forward step (functional clone of train_llada2_bd_oput.py:413-488)
# ---------------------------------------------------------------------------


def oput_forward_step(
    model: torch.nn.Module,
    micro_batch: Dict[str, torch.Tensor],
    *,
    block_diffusion_mode: bool,
    same_token_labels: bool,
    block_size: int,
    max_seq_len: int,
    bd_attn_mask_prototype: Optional[torch.Tensor],
    model_fwd_context,
    num_micro_batches: int,
    mask_token_id: int = 156895,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Run one OPUT forward+loss for a single micro batch.

    The micro batch must already be on the correct device. The function
    follows the original OPUT trainer step-for-step: build [noisy | clean]
    concatenation, run a no-grad rollout, replace masks with on-policy
    samples when ``flag`` is True, then forward the noisy half under the
    block-diffusion mask.
    """
    if not block_diffusion_mode:
        raise NotImplementedError(
            "OPUT branch only supports block_diffusion_mode=True in this trainer"
        )

    noisy_input_ids = micro_batch["noisy_input_ids"]
    clean_input_ids = micro_batch["input_ids"]
    bs = noisy_input_ids.shape[0]
    L_noisy = noisy_input_ids.shape[1]

    full_input_ids = torch.cat([noisy_input_ids, clean_input_ids], dim=1)

    dev = device if device is not None else noisy_input_ids.device
    noisy_pos = torch.arange(L_noisy, device=dev, dtype=torch.long)
    clean_pos = torch.arange(clean_input_ids.shape[1], device=dev, dtype=torch.long)
    position_ids = torch.cat([noisy_pos, clean_pos], dim=0).unsqueeze(0).expand(bs, -1).clone()

    attn = bd_attn_mask_prototype.to(device=dev).expand(bs, -1, -1, -1)

    labels = micro_batch["labels"]
    flag = micro_batch.get("flag")

    # On-policy rollout
    model.eval()
    with torch.no_grad():
        semi_logits = model(
            full_input_ids,
            attention_mask=attn,
            position_ids=position_ids,
        ).logits
        semi_input_ids = semi_logits.argmax(dim=-1)
        active_block_mask = full_input_ids[:, :L_noisy] == mask_token_id

        do_replace = bool(flag.item()) if isinstance(flag, torch.Tensor) else bool(flag)
        if do_replace:
            full_input_ids[:, :L_noisy] = torch.where(
                active_block_mask,
                semi_input_ids[:, :L_noisy],
                full_input_ids[:, :L_noisy],
            )
    model.train()

    fwd_inputs = {
        "input_ids": full_input_ids,
        "attention_mask": attn,
        "position_ids": position_ids,
    }

    with model_fwd_context:
        logits = model(**fwd_inputs, use_cache=False, output_router_logits=False).logits
        noisy_logits = logits[:, :L_noisy].contiguous()

        if same_token_labels:
            unscaled = F.cross_entropy(
                noisy_logits.view(-1, noisy_logits.shape[-1]),
                labels.view(-1),
                reduction="none",
            )
            denom = (labels != -100).sum().clamp_min(1)
            loss = unscaled.sum() / denom / num_micro_batches
        else:
            shifted_logits = noisy_logits[:, :-1, :].contiguous()
            shifted_labels = labels[:, 1:].contiguous()
            unscaled = F.cross_entropy(
                shifted_logits.view(-1, shifted_logits.shape[-1]),
                shifted_labels.view(-1),
                reduction="none",
            )
            denom = (shifted_labels != -100).sum().clamp_min(1)
            loss = unscaled.sum() / denom / num_micro_batches

    return loss


# ---------------------------------------------------------------------------
# FlowBlock forward step
# ---------------------------------------------------------------------------


def _simple_masked_lm_step(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    labels_full: torch.Tensor,
    prompt_length: int,
    response_end: int,
    *,
    noise_range: Tuple[float, float],
    mask_token_id: int,
    model_fwd_context,
    num_micro_batches: int,
) -> torch.Tensor:
    """Fallback when the response is too short for >=2 active blocks.

    Standard masked-LM CE on the response (no flowblock structure).
    """
    bs, L = input_ids.shape
    dev = input_ids.device
    sigma = random.uniform(*noise_range)
    rng = torch.rand((bs, L), device=dev)
    maskable = torch.zeros((bs, L), dtype=torch.bool, device=dev)
    maskable[:, prompt_length:response_end] = True
    flip = (rng < sigma) & maskable
    noisy = torch.where(flip, torch.full_like(input_ids, mask_token_id), input_ids)
    labels = torch.where(flip & (labels_full != -100), labels_full, torch.full_like(labels_full, -100))
    pos = torch.arange(L, device=dev).unsqueeze(0).expand(bs, -1)

    # Dummy no-grad forward to match the 2-forward pattern of the main flowblock
    # / OPUT branches. Required for FSDP collective parity across DP ranks; the
    # output is discarded.
    model.eval()
    with torch.no_grad():
        _ = model(
            noisy,
            attention_mask=None,
            position_ids=pos,
            use_cache=False,
            output_router_logits=False,
        ).logits
    model.train()

    with model_fwd_context:
        logits = model(
            noisy,
            attention_mask=None,
            position_ids=pos,
            use_cache=False,
            output_router_logits=False,
        ).logits
        unscaled = F.cross_entropy(
            logits.view(-1, logits.shape[-1]),
            labels.view(-1),
            reduction="none",
        )
        denom = (labels != -100).sum().clamp_min(1)
        loss = unscaled.sum() / denom / num_micro_batches
    return loss


def flowblock_forward_step(
    model: torch.nn.Module,
    micro_batch: Dict[str, torch.Tensor],
    *,
    block_size: int,
    window_weights: Dict[int, float],
    upstream_state_weights: Dict[str, float],
    noise_range: Tuple[float, float],
    enable_confidence_loss: bool,
    confidence_lambda: float,
    model_fwd_context,
    num_micro_batches: int,
    attn_dtype: torch.dtype,
    mask_token_id: int = 156895,
) -> torch.Tensor:
    """Run one FlowBlock forward+loss for a single (bs=1) micro batch."""
    input_ids = micro_batch["input_ids"]
    labels_full = micro_batch["labels"]
    bs, L = input_ids.shape
    if bs != 1:
        raise ValueError(
            f"flowblock_forward_step expects micro_batch_size=1, got bs={bs}"
        )

    prompt_length = int(micro_batch["prompt_length"].item())
    response_end = int(micro_batch["response_end"].item())
    response_len = max(response_end - prompt_length, 0)
    available_blocks = response_len // block_size

    if available_blocks < 2:
        return _simple_masked_lm_step(
            model=model,
            input_ids=input_ids,
            labels_full=labels_full,
            prompt_length=prompt_length,
            response_end=response_end,
            noise_range=noise_range,
            mask_token_id=mask_token_id,
            model_fwd_context=model_fwd_context,
            num_micro_batches=num_micro_batches,
        )

    W = sample_window_size(window_weights, max_W=available_blocks)
    if W < 2:
        W = 2
    B_rel = random.randint(0, available_blocks - W)

    active_left = prompt_length + B_rel * block_size
    block_B_end = active_left + block_size
    active_right = active_left + W * block_size
    downstream_start = block_B_end
    downstream_end = active_right

    state_mode = sample_state_mode(upstream_state_weights)
    if state_mode == "hybrid":
        # Hybrid soft-embedding mode is intentionally disabled in the first
        # SFT round. Implementing it requires manual ``embedding_layer(...)``
        # calls outside ``model.forward()``, whose count varies with state_mode
        # and breaks FSDP collective parity across DP ranks (NCCL timeout).
        # DMax's OPUT itself trains on hard top-1 tokens (paper's x_t^(p)),
        # not soft embeddings -- soft hybrid is an inference-side SPD trick.
        # Treat hybrid as on_policy here (hard top-1 is the conf=1 limit of
        # hybrid). To re-enable real hybrid, refactor OPUT branch to also use
        # ``inputs_embeds`` so the manual emb-call count matches.
        state_mode = "on_policy"

    dev = input_ids.device
    pos = torch.arange(L, device=dev).unsqueeze(0).expand(bs, -1)

    # ---------- No-grad rollout for B (UNCONDITIONAL) ----------
    # MUST run on every step regardless of state_mode: FSDP collectives are
    # tied to model.forward() calls, so all DP ranks must invoke the same
    # number of forwards or NCCL all-gather queues drift and watchdog times
    # out. The rollout output is discarded when state_mode == "clean".
    rollout_ids = input_ids.clone()
    rollout_ids[:, active_left:block_B_end] = mask_token_id
    rollout_mask = build_flowblock_attn_mask(
        prompt_length=prompt_length,
        active_left=active_left,
        active_right=block_B_end,
        block_size=block_size,
        seq_len=L,
        device=dev,
        dtype=attn_dtype,
    ).expand(bs, -1, -1, -1)

    model.eval()
    with torch.no_grad():
        rollout_logits = model(
            rollout_ids,
            attention_mask=rollout_mask,
            position_ids=pos,
            use_cache=False,
            output_router_logits=False,
        ).logits[:, active_left:block_B_end]
        top1_ids = rollout_logits.argmax(dim=-1)
    model.train()

    # ---------- Construct main input_ids ----------
    # state_mode="clean":      block B keeps ground-truth tokens
    # state_mode="on_policy":  block B replaced with rollout top-1 tokens
    # Downstream blocks always get random mask noise (mask ratio ~ U[low,high]).
    sigma = random.uniform(*noise_range)
    main_input_ids = input_ids.clone()
    if state_mode == "on_policy":
        main_input_ids[:, active_left:block_B_end] = top1_ids
    elif state_mode != "clean":
        raise ValueError(f"Unknown state_mode: {state_mode!r}")

    rng = torch.rand((bs, downstream_end - downstream_start), device=dev)
    flip = rng < sigma
    seg = main_input_ids[:, downstream_start:downstream_end].clone()
    seg = torch.where(flip, torch.full_like(seg, mask_token_id), seg)
    main_input_ids[:, downstream_start:downstream_end] = seg
    is_masked_full = main_input_ids == mask_token_id  # downstream mask positions

    # ---------- Build labels ----------
    downstream_loss = torch.zeros_like(labels_full, dtype=torch.bool)
    downstream_loss[:, downstream_start:downstream_end] = True
    valid = downstream_loss & is_masked_full & (labels_full != -100)
    labels = torch.where(valid, labels_full, torch.full_like(labels_full, -100))

    # ---------- Main forward ----------
    # Pass input_ids (NOT inputs_embeds) so the embedding lookup happens
    # inside model.forward() exactly like OPUT, ensuring identical FSDP
    # all-gather counts across both branches.
    main_mask = build_flowblock_attn_mask(
        prompt_length=prompt_length,
        active_left=active_left,
        active_right=active_right,
        block_size=block_size,
        seq_len=L,
        device=dev,
        dtype=attn_dtype,
    ).expand(bs, -1, -1, -1)

    with model_fwd_context:
        logits = model(
            main_input_ids,
            attention_mask=main_mask,
            position_ids=pos,
            use_cache=False,
            output_router_logits=False,
        ).logits

        unscaled = F.cross_entropy(
            logits.view(-1, logits.shape[-1]),
            labels.view(-1),
            reduction="none",
        )
        denom = valid.sum().clamp_min(1)
        loss = unscaled.sum() / denom / num_micro_batches

        if enable_confidence_loss and confidence_lambda > 0:
            conf_loss = compute_confidence_loss(logits, labels)
            loss = loss + confidence_lambda * conf_loss / num_micro_batches

    return loss
