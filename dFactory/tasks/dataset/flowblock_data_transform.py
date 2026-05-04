"""Data transform for FlowBlock-SFT.

Dispatches per-sample on ``example["replay_mode"]``:

- ``"oput"``  -> delegate to the existing :func:`process_mdm_sft_example`,
                 producing the two-pass DMax OPUT inputs (input_ids,
                 noisy_input_ids, attention_mask, labels, flag).
- ``"flowblock"`` -> produce a single-half sample carrying enough metadata
                 for the trainer to construct the FlowBlock-shaped input on
                 the fly: clean ``input_ids`` over the full ``max_seq_len``,
                 ``labels`` with prompt and trailing-EOS positions set to
                 -100, and ``prompt_length`` for block-boundary lookup.

To keep the dataloader collate happy, both branches return the same set of
keys with consistent shapes. Fields unused by a branch are filled with safe
placeholders (clones / zeros). The mode is exposed both as a string in
``replay_mode_str`` (preserved by the dataloader through ``meta`` passthrough)
and as a 0/1 ``replay_mode`` LongTensor for in-batch dispatch.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch

try:
    # Standard import path when the trainer treats ``dataset`` as a package.
    from .data_transform import (
        apply_chat_template_mdm,
        process_mdm_sft_example,
        sft_noise_transition,
    )
except ImportError:
    # Fallback for direct module loading (e.g. unit tests that bypass the
    # ``dataset/__init__.py`` chain to avoid heavy veomni imports).
    from data_transform import (  # type: ignore[no-redef]
        apply_chat_template_mdm,
        process_mdm_sft_example,
        sft_noise_transition,
    )


REPLAY_MODE_OPUT = 0
REPLAY_MODE_FLOWBLOCK = 1


def _build_flowblock_sample(
    example: Dict[str, Any],
    tokenizer,
    max_seq_len: int,
    text_keys: Union[str, List[str]] = "messages",
    mask_token_id: int = 156895,
) -> Dict[str, "torch.Tensor"]:
    if isinstance(text_keys, str):
        messages = example[text_keys]
    elif isinstance(text_keys, list):
        for key in text_keys:
            if key in example:
                messages = example[key]
                break
        else:
            raise ValueError(
                f"None of the keys {text_keys} are found in the example."
            )
    else:
        raise ValueError(
            f"text_keys must be a str or list of str, got {type(text_keys)}"
        )

    input_ids, prompt_length = apply_chat_template_mdm(
        messages=messages, tokenizer=tokenizer, max_length=max_seq_len
    )

    labels = input_ids.clone()
    labels[:prompt_length] = -100

    eos_id = tokenizer.pad_token_id
    not_eos = (input_ids != eos_id)
    if torch.any(not_eos):
        last_not_eos = torch.nonzero(not_eos, as_tuple=False)[-1].item()
        run_start = last_not_eos + 1
    else:
        run_start = 0

    if run_start < input_ids.numel():
        start = max(run_start + 32, prompt_length)
        if start < input_ids.numel():
            labels[start:] = -100

    response_end = min(run_start, input_ids.numel())

    return {
        "input_ids": input_ids,
        "noisy_input_ids": input_ids.clone(),
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
        "flag": torch.tensor(False),
        "prompt_length": torch.tensor(int(prompt_length), dtype=torch.long),
        "response_end": torch.tensor(int(response_end), dtype=torch.long),
        "replay_mode": torch.tensor(REPLAY_MODE_FLOWBLOCK, dtype=torch.long),
    }


def _augment_oput_sample(
    sample: Dict[str, "torch.Tensor"],
    prompt_length: int,
    response_end: int,
) -> Dict[str, "torch.Tensor"]:
    sample["prompt_length"] = torch.tensor(int(prompt_length), dtype=torch.long)
    sample["response_end"] = torch.tensor(int(response_end), dtype=torch.long)
    sample["replay_mode"] = torch.tensor(REPLAY_MODE_OPUT, dtype=torch.long)
    return sample


def process_flowblock_example(
    example: Dict[str, Any],
    tokenizer,
    max_seq_len: int,
    text_keys: Union[str, List[str]] = "messages",
    noise_range: Tuple[float, float] = (0.3, 0.8),
    mask_token_id: int = 156895,
    source_name: Optional[str] = None,
) -> List[Dict[str, "torch.Tensor"]]:
    replay_mode = example.get("replay_mode", "oput")

    if replay_mode == "oput":
        # The OPUT path needs `flag` in the example; fall back to False if missing.
        if "flag" not in example:
            example = dict(example)
            example["flag"] = False
        out_list = process_mdm_sft_example(
            example=example,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            text_keys=text_keys,
            noise_range=noise_range,
            mask_token_id=mask_token_id,
            source_name=source_name,
        )
        # Recompute prompt_length/response_end from the produced clean ids so
        # the trainer can locate block boundaries even on OPUT samples (used
        # for diagnostics only on the OPUT branch).
        for sample in out_list:
            input_ids = sample["input_ids"]
            labels = sample["labels"]
            try:
                prompt_length = int(
                    torch.nonzero(labels != -100, as_tuple=False)[0].item()
                )
            except IndexError:
                prompt_length = int(input_ids.numel())
            eos_id = tokenizer.pad_token_id
            not_eos = (input_ids != eos_id)
            if torch.any(not_eos):
                last_not_eos = torch.nonzero(not_eos, as_tuple=False)[-1].item()
                response_end = last_not_eos + 1
            else:
                response_end = prompt_length
            _augment_oput_sample(sample, prompt_length, response_end)
        return out_list

    if replay_mode == "flowblock":
        return [
            _build_flowblock_sample(
                example=example,
                tokenizer=tokenizer,
                max_seq_len=max_seq_len,
                text_keys=text_keys,
                mask_token_id=mask_token_id,
            )
        ]

    raise ValueError(f"Unknown replay_mode: {replay_mode!r}")
