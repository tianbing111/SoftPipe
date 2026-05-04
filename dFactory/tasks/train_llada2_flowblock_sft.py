"""FlowBlock-SFT trainer.

Standalone entry. Skeleton mirrors ``train_llada2_bd_oput.py`` (FSDP / MoE /
dataloader / checkpoint plumbing) but the per-micro-batch forward dispatches
on ``replay_mode``:

- ``oput``     -> ``flowblock_sft_utils.oput_forward_step``
- ``flowblock`` -> ``flowblock_sft_utils.flowblock_forward_step``

micro_batch_size MUST be 1: OPUT and FlowBlock paths use different
attention-mask shapes, so per-sample dispatch only works when each micro
batch contains exactly one sample.
"""

import json
import os
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
import torch.distributed as dist
import wandb
from tqdm import trange

from veomni.checkpoint import build_checkpointer, ckpt_to_state_dict
from veomni.data import build_dataloader, build_iterative_dataset, build_mapping_dataset
from veomni.distributed.offloading import build_activation_offloading_context
from veomni.distributed.parallel_state import get_parallel_state, init_parallel_state
from veomni.distributed.torch_parallelize import build_parallelize_model
from veomni.models import (
    build_foundation_model,
    build_tokenizer,
    save_model_assets,
    save_model_weights,
)
from veomni.optim import build_lr_scheduler, build_optimizer
from veomni.utils import helper
from veomni.utils.arguments import (
    DataArguments,
    ModelArguments,
    TrainingArguments,
    parse_args,
    save_args,
)
from veomni.utils.device import (
    get_device_type,
    get_nccl_backend,
    get_torch_device,
    synchronize,
)
from veomni.utils.dist_utils import all_reduce
from veomni.models.registry import ModelRegistry

ModelRegistry.register_modeling_path("models.llada2_moe")

from dataset import build_local_dataset
from dataset.flowblock_data_transform import (
    REPLAY_MODE_FLOWBLOCK,
    REPLAY_MODE_OPUT,
    process_flowblock_example,
)
from flowblock_sft_utils import (
    build_block_diffusion_mask_prototype,
    flowblock_forward_step,
    oput_forward_step,
)


logger = helper.create_logger(__name__)


# ---------------------------------------------------------------------------
# Argument dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FlowBlockModelArguments(ModelArguments):
    attn_implementation: Optional[Literal["eager", "sdpa", "flex_attention"]] = field(
        default="sdpa",
        metadata={"help": "Must be sdpa or eager (4D mask requires it)."},
    )


@dataclass
class FlowBlockDataArguments(DataArguments):
    data_type: Literal["conversation", "tokenid"] = field(
        default="conversation",
        metadata={"help": "Type of training data."},
    )
    datasets_type: Literal["mapping", "local"] = field(
        default="mapping",
        metadata={"help": "Type of dataset backend."},
    )
    text_keys: str = field(
        default="messages",
        metadata={"help": "Field name for messages."},
    )
    noise_range_low: float = field(
        default=0.6,
        metadata={"help": "Lower bound of mask ratio for downstream blocks."},
    )
    noise_range_high: float = field(
        default=0.9,
        metadata={"help": "Upper bound of mask ratio for downstream blocks."},
    )

    def __post_init__(self):
        super().__post_init__()
        if self.noise_range_low > self.noise_range_high:
            raise ValueError(
                f"noise_range_low ({self.noise_range_low}) > "
                f"noise_range_high ({self.noise_range_high})"
            )


@dataclass
class FlowBlockTrainingArguments(TrainingArguments):
    beta1: float = field(default=0.9)
    beta2: float = field(default=0.999)
    block_diffusion_mode: bool = field(
        default=True,
        metadata={"help": "Required True for OPUT-replay branch."},
    )
    block_size: int = field(default=32)
    same_token_labels: bool = field(default=True)
    # FlowBlock-specific knobs (parsed via the train.* namespace for simplicity)
    fb_window_2: float = field(default=0.7)
    fb_window_3: float = field(default=0.2)
    fb_window_4: float = field(default=0.1)
    fb_state_clean: float = field(default=0.3)
    fb_state_on_policy: float = field(default=0.3)
    fb_state_hybrid: float = field(default=0.4)
    fb_enable_confidence_loss: bool = field(default=False)
    fb_confidence_lambda: float = field(default=0.02)


@dataclass
class Arguments:
    model: "FlowBlockModelArguments" = field(default_factory=FlowBlockModelArguments)
    data: "FlowBlockDataArguments" = field(default_factory=FlowBlockDataArguments)
    train: "FlowBlockTrainingArguments" = field(default_factory=FlowBlockTrainingArguments)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    dist.init_process_group(backend=get_nccl_backend())
    args = parse_args(Arguments)
    logger.info(
        f"Process rank: {args.train.global_rank}, world size: {args.train.world_size}"
    )
    logger.info_rank0(json.dumps(asdict(args), indent=2))
    get_torch_device().set_device(f"{get_device_type()}:{args.train.local_rank}")
    helper.set_seed(args.train.seed, args.train.enable_full_determinism)
    if args.train.local_rank == 0:
        helper.enable_third_party_logging()

    if args.train.global_rank == 0:
        save_args(args, args.train.output_dir)

    if args.train.micro_batch_size != 1:
        raise ValueError(
            "FlowBlock-SFT trainer requires micro_batch_size=1 (per-sample "
            "dispatch needs single-sample micro batches)."
        )

    Checkpointer = build_checkpointer(
        dist_backend=args.train.data_parallel_mode,
        ckpt_manager=args.train.ckpt_manager,
    )

    init_parallel_state(
        dp_size=args.train.data_parallel_size,
        dp_replicate_size=args.train.data_parallel_replicate_size,
        dp_shard_size=args.train.data_parallel_shard_size,
        tp_size=args.train.tensor_parallel_size,
        ep_size=args.train.expert_parallel_size,
        pp_size=args.train.pipeline_parallel_size,
        cp_size=args.train.context_parallel_size,
        ulysses_size=args.train.ulysses_parallel_size,
        dp_mode=args.train.data_parallel_mode,
    )

    logger.info_rank0("Prepare data")
    tokenizer = build_tokenizer(args.model.tokenizer_path)
    if args.data.data_type != "conversation":
        raise NotImplementedError(
            "FlowBlock-SFT only supports data_type=conversation."
        )
    if not tokenizer.chat_template:
        raise ValueError("No chat template found in the tokenizer.")

    transform = partial(
        process_flowblock_example,
        tokenizer=tokenizer,
        max_seq_len=args.data.max_seq_len,
        text_keys=args.data.text_keys,
        noise_range=(args.data.noise_range_low, args.data.noise_range_high),
        mask_token_id=156895,
    )

    if args.data.dataloader_type != "native":
        raise NotImplementedError(
            f"Unsupported dataloader_type: {args.data.dataloader_type}"
        )

    if args.data.datasets_type == "iterable":
        logger.info_rank0("Building iterative dataset")
        train_dataset = build_iterative_dataset(
            args.data.train_path, transform=transform, seed=args.train.seed
        )
    elif args.data.datasets_type == "mapping":
        logger.info_rank0("Building mapping dataset")
        train_dataset = build_mapping_dataset(
            args.data.train_path, transform=transform
        )
    elif args.data.datasets_type == "local":
        logger.info_rank0("Building local dataset")
        train_dataset = build_local_dataset(
            args.data.train_path, transform=transform
        )
    else:
        raise NotImplementedError(args.data.datasets_type)

    dataset_length = (
        None if not hasattr(train_dataset, "__len__") else len(train_dataset)
    )
    if args.data.datasets_type in ("mapping", "local"):
        dataset_length = dataset_length / args.train.data_parallel_size
    args.train.compute_train_steps(
        args.data.max_seq_len, args.data.train_size, dataset_length
    )

    train_dataloader = build_dataloader(
        dataset=train_dataset,
        micro_batch_size=args.train.micro_batch_size,
        global_batch_size=args.train.global_batch_size,
        dataloader_batch_size=args.train.dataloader_batch_size,
        seed=args.train.seed,
        max_seq_len=args.data.max_seq_len,
        train_steps=args.train.train_steps,
        rmpad=args.train.rmpad,
        rmpad_with_pos_ids=args.train.rmpad_with_pos_ids,
        bsz_warmup_ratio=args.train.bsz_warmup_ratio,
        bsz_warmup_init_mbtoken=args.train.bsz_warmup_init_mbtoken,
        dyn_bsz_margin=args.train.dyn_bsz_margin,
        dyn_bsz_buffer_size=args.train.dyn_bsz_buffer_size,
        num_workers=args.data.num_workers,
        drop_last=args.data.drop_last,
        pin_memory=args.data.pin_memory,
        prefetch_factor=args.data.prefetch_factor,
    )

    logger.info_rank0("Prepare model")
    model = build_foundation_model(
        config_path=args.model.config_path,
        weights_path=args.model.model_path,
        torch_dtype="float32" if args.train.enable_mixed_precision else "bfloat16",
        attn_implementation=args.model.attn_implementation,
        moe_implementation=args.model.moe_implementation,
        init_device=args.train.init_device,
        force_use_huggingface=args.model.force_use_huggingface,
    )
    model_config = model.config
    helper.print_device_mem_info("VRAM usage after building model")

    get_optimizer_pre_hook = getattr(model, "get_optimizer_pre_hook", None)
    model = build_parallelize_model(
        model,
        init_device=args.train.init_device,
        weights_path=args.model.model_path,
        enable_full_shard=args.train.enable_full_shard,
        enable_mixed_precision=args.train.enable_mixed_precision,
        enable_gradient_checkpointing=args.train.enable_gradient_checkpointing,
        enable_fsdp_offload=args.train.enable_fsdp_offload,
        basic_modules=model._no_split_modules + args.model.basic_modules,
        enable_reentrant=args.train.enable_reentrant,
        enable_forward_prefetch=args.train.enable_forward_prefetch,
        broadcast_model_weights_from_rank0=args.train.broadcast_model_weights_from_rank0,
    )

    optimizer = build_optimizer(
        model,
        lr=args.train.lr,
        betas=(args.train.beta1, args.train.beta2),
        weight_decay=args.train.weight_decay,
        fused=True,
        optimizer_type=args.train.optimizer,
    )
    if get_optimizer_pre_hook is not None:
        optimizer.register_step_pre_hook(
            get_optimizer_pre_hook(model, model_config, args.train.data_parallel_mode)
        )

    lr_scheduler = build_lr_scheduler(
        optimizer,
        train_steps=args.train.train_steps * args.train.num_train_epochs,
        lr=args.train.lr,
        lr_min=args.train.lr_min,
        lr_decay_style=args.train.lr_decay_style,
        lr_decay_ratio=args.train.lr_decay_ratio,
        lr_warmup_ratio=args.train.lr_warmup_ratio,
        lr_start=args.train.lr_start,
    )

    if args.train.global_rank == 0:
        if args.train.use_wandb:
            wandb.init(
                project=args.train.wandb_project,
                name=args.train.wandb_name,
                config={
                    **vars(args.model),
                    **vars(args.data),
                    **vars(args.train),
                },
            )
        model_assets = [model_config, tokenizer]
        save_model_assets(args.train.model_assets_dir, model_assets)
    else:
        model_assets = [model_config, tokenizer]

    if args.train.profile_this_rank:
        profiler = helper.create_profiler(
            start_step=args.train.profile_start_step,
            end_step=args.train.profile_end_step,
            trace_dir=args.train.profile_trace_dir,
            record_shapes=args.train.profile_record_shapes,
            profile_memory=args.train.profile_profile_memory,
            with_stack=args.train.profile_with_stack,
            global_rank=args.train.global_rank,
        )
        profiler.start()

    start_epoch, start_step, global_step = 0, 0, 0
    save_checkpoint_path = None
    environ_meter = helper.EnvironMeter(
        config=model_config,
        global_batch_size=args.train.global_batch_size,
        rmpad=args.train.rmpad,
        rmpad_with_pos_ids=args.train.rmpad_with_pos_ids,
        empty_cache_steps=args.train.empty_cache_steps,
        enable_multisource=args.data.enable_multisource,
        dataloader=train_dataloader,
        data_path=args.data.train_path,
    )

    if args.train.load_checkpoint_path:
        state = {"model": model, "optimizer": optimizer, "extra_state": {}}
        Checkpointer.load(args.train.load_checkpoint_path, state)
        global_step = state["extra_state"]["global_step"]
        start_epoch = global_step // args.train.train_steps
        start_step = global_step % args.train.train_steps
        lr_scheduler.load_state_dict(state["extra_state"]["lr_scheduler"])
        train_dataloader.load_state_dict(state["extra_state"]["train_dataloader"])
        environ_meter.load_state_dict(state["extra_state"]["environ_meter"])
        torch.set_rng_state(state["extra_state"]["torch_rng_state"])
        if start_step == 0:
            iter(train_dataloader)
        dist.barrier()
        logger.info_rank0(
            f"Loaded checkpoint from {args.train.load_checkpoint_path}"
        )

    # Pre-build OPUT block-diffusion attention bias prototype (used by OPUT branch)
    bd_dtype = torch.float32 if args.train.enable_mixed_precision else torch.bfloat16
    bd_attn_mask_prototype = build_block_diffusion_mask_prototype(
        max_seq_len=args.data.max_seq_len,
        block_size=args.train.block_size,
        dtype=bd_dtype,
    )

    helper.empty_cache()
    model_fwd_context, model_bwd_context = build_activation_offloading_context(
        args.train.enable_activation_offload,
        args.train.enable_gradient_checkpointing,
        args.train.activation_gpu_limit,
    )
    model.train()

    window_weights = {
        2: args.train.fb_window_2,
        3: args.train.fb_window_3,
        4: args.train.fb_window_4,
    }
    upstream_state_weights = {
        "clean": args.train.fb_state_clean,
        "on_policy": args.train.fb_state_on_policy,
        "hybrid": args.train.fb_state_hybrid,
    }
    noise_range = (args.data.noise_range_low, args.data.noise_range_high)

    logger.info_rank0(
        f"FlowBlock config: window_weights={window_weights}, "
        f"upstream_state_weights={upstream_state_weights}, "
        f"noise_range={noise_range}, "
        f"confidence_loss={args.train.fb_enable_confidence_loss}"
    )
    logger.info(
        f"rank{args.train.local_rank} Start training, "
        f"train_steps: {args.train.train_steps}, "
        f"epochs: {args.train.num_train_epochs}"
    )

    for epoch in range(start_epoch, args.train.num_train_epochs):
        if hasattr(train_dataloader, "set_epoch"):
            train_dataloader.set_epoch(epoch)

        data_loader_tqdm = trange(
            args.train.train_steps,
            desc=f"Epoch {epoch + 1}/{args.train.num_train_epochs}",
            total=args.train.train_steps,
            initial=start_step,
            disable=args.train.local_rank != 0,
        )
        data_iterator = iter(train_dataloader)

        for _ in range(start_step, args.train.train_steps):
            global_step += 1

            try:
                micro_batches: List[Dict[str, Any]] = next(data_iterator)
            except StopIteration:
                logger.info(
                    f"epoch:{epoch} dataloader exhausted (drop_last={args.data.drop_last})"
                )
                break

            if global_step == 1:
                helper.print_example(example=micro_batches[0], rank=args.train.local_rank)

            total_loss = 0.0
            n_flow = 0
            n_oput = 0

            synchronize()
            start_time = time.time()
            num_micro = len(micro_batches)
            for micro_batch in micro_batches:
                environ_meter.add(micro_batch)
                if args.data.enable_multisource:
                    micro_batch.pop("ds_idx", None)
                    micro_batch.pop("source_name", None)

                # Move tensors to device
                micro_batch = {
                    k: v.to(get_device_type(), non_blocking=True)
                    if isinstance(v, torch.Tensor)
                    else v
                    for k, v in micro_batch.items()
                }

                replay_mode_t = micro_batch.get("replay_mode")
                if replay_mode_t is None:
                    raise RuntimeError(
                        "replay_mode missing in micro_batch -- did you build "
                        "the dataset with build_flowblock_sft_dataset.py?"
                    )
                # micro_batch_size == 1 enforced above; broadcast scalar.
                replay_mode_int = int(replay_mode_t.flatten()[0].item())

                if replay_mode_int == REPLAY_MODE_OPUT:
                    n_oput += 1
                    loss = oput_forward_step(
                        model,
                        micro_batch,
                        block_diffusion_mode=args.train.block_diffusion_mode,
                        same_token_labels=args.train.same_token_labels,
                        block_size=args.train.block_size,
                        max_seq_len=args.data.max_seq_len,
                        bd_attn_mask_prototype=bd_attn_mask_prototype,
                        model_fwd_context=model_fwd_context,
                        num_micro_batches=num_micro,
                        device=get_device_type(),
                    )
                elif replay_mode_int == REPLAY_MODE_FLOWBLOCK:
                    n_flow += 1
                    loss = flowblock_forward_step(
                        model,
                        micro_batch,
                        block_size=args.train.block_size,
                        window_weights=window_weights,
                        upstream_state_weights=upstream_state_weights,
                        noise_range=noise_range,
                        enable_confidence_loss=args.train.fb_enable_confidence_loss,
                        confidence_lambda=args.train.fb_confidence_lambda,
                        model_fwd_context=model_fwd_context,
                        num_micro_batches=num_micro,
                        attn_dtype=bd_dtype,
                    )
                else:
                    raise ValueError(f"Unknown replay_mode int: {replay_mode_int}")

                with model_bwd_context:
                    loss.backward()

                total_loss += loss.item()
                del micro_batch

            if hasattr(model, "clip_grad_norm_"):
                _gn = model.clip_grad_norm_(args.train.max_grad_norm)
                grad_norm = _gn.item() if hasattr(_gn, "item") else float(_gn)
            else:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.train.max_grad_norm
                )

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            if hasattr(grad_norm, "full_tensor"):
                grad_norm = grad_norm.full_tensor().item()

            total_loss, grad_norm = all_reduce(
                (total_loss, grad_norm), group=get_parallel_state().fsdp_group
            )
            synchronize()
            delta_time = time.time() - start_time
            lr = max(lr_scheduler.get_last_lr())
            train_metrics = environ_meter.step(delta_time, global_step=global_step)

            data_loader_tqdm.set_postfix_str(
                f"loss: {total_loss:.3f}, gn: {grad_norm:.2f}, lr: {lr:.2e}, "
                f"flow/oput: {n_flow}/{n_oput}"
            )
            data_loader_tqdm.update()

            if args.train.global_rank == 0 and args.train.use_wandb:
                train_metrics.update(
                    {
                        "training/loss": total_loss,
                        "training/grad_norm": grad_norm,
                        "training/lr": lr,
                        "training/n_flowblock_per_step": n_flow,
                        "training/n_oput_per_step": n_oput,
                    }
                )
                wandb.log(train_metrics, step=global_step)

            if args.train.profile_this_rank and global_step <= args.train.profile_end_step:
                profiler.step()
                if global_step == args.train.profile_end_step:
                    profiler.stop()

            if args.train.save_steps and global_step % args.train.save_steps == 0:
                helper.empty_cache()
                save_checkpoint_path = os.path.join(
                    args.train.save_checkpoint_path, f"global_step_{global_step}"
                )
                state = {
                    "model": model,
                    "optimizer": optimizer,
                    "extra_state": {
                        "global_step": global_step,
                        "lr_scheduler": lr_scheduler.state_dict(),
                        "train_dataloader": train_dataloader.state_dict(),
                        "environ_meter": environ_meter.state_dict(),
                        "torch_rng_state": torch.get_rng_state(),
                    },
                }
                Checkpointer.save(
                    args.train.save_checkpoint_path, state, global_steps=global_step
                )
                dist.barrier()
                logger.info_rank0(
                    f"Distributed checkpoint saved at {save_checkpoint_path}"
                )

                if args.train.global_rank == 0 and args.train.save_hf_weights:
                    try:
                        hf_weights_path = os.path.join(save_checkpoint_path, "hf_ckpt")
                        helper.empty_cache()
                        logger.info_rank0(
                            f"Converting to HF weights at {hf_weights_path}..."
                        )
                        model_state_dict = ckpt_to_state_dict(
                            save_checkpoint_path=save_checkpoint_path,
                            output_dir=args.train.output_dir,
                            ckpt_manager=args.train.ckpt_manager,
                        )
                        save_model_weights(
                            hf_weights_path, model_state_dict, model_assets=model_assets
                        )
                        logger.info_rank0(
                            f"HF checkpoint saved at {hf_weights_path}"
                        )
                        del model_state_dict
                        helper.empty_cache()
                    except Exception as e:
                        logger.info_rank0(f"Failed to save HF checkpoint: {e}")
                dist.barrier()

        data_loader_tqdm.close()
        start_step = 0
        helper.print_device_mem_info(f"VRAM usage after epoch {epoch + 1}")
        if args.train.save_epochs and (epoch + 1) % args.train.save_epochs == 0:
            helper.empty_cache()
            save_checkpoint_path = os.path.join(
                args.train.save_checkpoint_path, f"global_step_{global_step}"
            )
            state = {
                "model": model,
                "optimizer": optimizer,
                "extra_state": {
                    "global_step": global_step,
                    "lr_scheduler": lr_scheduler.state_dict(),
                    "train_dataloader": train_dataloader.state_dict(),
                    "environ_meter": environ_meter.state_dict(),
                    "torch_rng_state": torch.get_rng_state(),
                },
            }
            Checkpointer.save(
                args.train.save_checkpoint_path, state, global_steps=global_step
            )
            dist.barrier()
            logger.info_rank0(
                f"Distributed checkpoint saved at {save_checkpoint_path}"
            )

    synchronize()
    del optimizer, lr_scheduler
    helper.empty_cache()
    if (
        args.train.global_rank == 0
        and args.train.save_hf_weights
        and save_checkpoint_path is not None
    ):
        hf_weights_path = os.path.join(save_checkpoint_path, "hf_ckpt")
        model_state_dict = ckpt_to_state_dict(
            save_checkpoint_path=save_checkpoint_path,
            output_dir=args.train.output_dir,
            ckpt_manager=args.train.ckpt_manager,
        )
        save_model_weights(
            hf_weights_path, model_state_dict, model_assets=model_assets
        )
        logger.info_rank0(f"HF checkpoint saved at {hf_weights_path}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
