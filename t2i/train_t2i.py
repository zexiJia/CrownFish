"""
T2I: NextDiT training in DINOv3 latent space.

Supports two encoding modes:
  - fused : DiT generates z_fused (final + shallow correction) directly.
            Decoded by the multi-scale autoencoder without a predictor.
  - final : DiT generates only the DINOv3 final-block features.
            Decoded via Stage-2 predictor → z_fused → decoder.

Uses PyTorch FSDP for distributed training.
"""

import argparse
from collections import OrderedDict, defaultdict
import contextlib
from copy import deepcopy
from datetime import datetime
import functools
from functools import partial
import json
import logging
import os
import random
import socket
import math
import sys
from time import time

from PIL import Image
import numpy as np
import torch

try:
    torch.is_autocast_enabled("cuda")
except TypeError:
    _orig_is_autocast_enabled = torch.is_autocast_enabled
    torch.is_autocast_enabled = lambda *args, **kwargs: _orig_is_autocast_enabled()
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullStateDictConfig,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image
from transformers import AutoModel, AutoTokenizer
from omegaconf import OmegaConf
import re

from data import DataNoReportException, ItemProcessor, MyDataset, read_general, build_wds_dataloader
import yaml
from util import (
    generate_crop_size_list,
    to_rgb_if_rgba,
    var_center_crop,
    distributed_init,
    get_intra_node_process_group,
    instantiate_from_config,
    SmoothedValue,
)
import models
from transport import create_transport


#############################################################################
#                            Data Item Processor                            #
#############################################################################

class NonRGBError(DataNoReportException):
    pass


class T2IItemProcessor(ItemProcessor):
    def __init__(self, transform, use_long_cap=False):
        self.image_transform = transform
        self.special_format_set = set()
        self.text_len_weights = [0.0, 0.0, 1.0] if use_long_cap else [0.1, 0.35, 0.55]

    def process_item(self, data_item, training_mode=False):
        if "super_high_quality_caption" in data_item:
            url = data_item["image_path"]
            image = Image.open(read_general(url))
            text = data_item["super_high_quality_caption"]
            system_prompt = (
                "You are an assistant designed to generate high-quality images "
                "with the highest degree of image-text alignment based on textual prompts. "
                "<Prompt Start> "
            )
        elif "path" in data_item:
            url = data_item["path"]
            image = Image.open(read_general(url))
            text = data_item["prompt"]
            system_prompt = (
                "You are an assistant designed to generate high-quality images "
                "based on user prompts. <Prompt Start> "
            )
        else:
            raise ValueError(f"Unrecognized item: {data_item}")

        if image.mode.upper() != "RGB":
            mode = image.mode.upper()
            if mode not in self.special_format_set:
                self.special_format_set.add(mode)
                print(mode, url)
            if mode == "RGBA":
                image = to_rgb_if_rgba(image)
            elif mode in ("P", "L"):
                image = image.convert("RGB")
            else:
                raise NonRGBError()

        image = self.image_transform(image)

        if text is None or text.strip() == "":
            text = ""
        text = system_prompt + text

        return image, text


#############################################################################
#                           Training Utilities                              #
#############################################################################

def dataloader_collate_fn(samples):
    image = [x[0] for x in samples]
    caps = [x[1] for x in samples]
    return image, caps


def get_train_sampler(dataset, rank, world_size, global_batch_size, max_steps, resume_step, seed):
    sample_indices = torch.empty([max_steps * global_batch_size // world_size], dtype=torch.long)
    epoch_id, fill_ptr, offs = 0, 0, 0
    while fill_ptr < sample_indices.size(0):
        g = torch.Generator()
        g.manual_seed(seed + epoch_id)
        epoch_sample_indices = torch.randperm(len(dataset), generator=g)
        epoch_id += 1
        epoch_sample_indices = epoch_sample_indices[(rank + offs) % world_size :: world_size]
        offs = (offs + world_size - len(dataset) % world_size) % world_size
        epoch_sample_indices = epoch_sample_indices[: sample_indices.size(0) - fill_ptr]
        sample_indices[fill_ptr : fill_ptr + epoch_sample_indices.size(0)] = epoch_sample_indices
        fill_ptr += epoch_sample_indices.size(0)
    return sample_indices[resume_step * global_batch_size // world_size :].tolist()


@torch.no_grad()
def update_ema(ema_model, model, decay=0.95):
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    assert set(ema_params.keys()) == set(model_params.keys())
    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def cleanup():
    dist.destroy_process_group()


def create_logger():
    if dist.get_rank() == 0:
        logging.basicConfig(
            level=logging.INFO,
            format="[\033[34m%(asctime)s\033[0m] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[logging.StreamHandler()],
        )
        logger = logging.getLogger(__name__)
    else:
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def setup_lm_fsdp_sync(model: nn.Module) -> FSDP:
    model = FSDP(
        model,
        auto_wrap_policy=functools.partial(
            lambda_auto_wrap_policy,
            lambda_fn=lambda m: m in list(model.layers),
        ),
        process_group=get_intra_node_process_group(),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(
            param_dtype=next(model.parameters()).dtype,
        ),
        device_id=torch.cuda.current_device(),
        sync_module_states=True,
        limit_all_gathers=True,
        use_orig_params=True,
    )
    torch.cuda.synchronize()
    return model


def setup_fsdp_sync(model: nn.Module, args: argparse.Namespace) -> FSDP:
    model = FSDP(
        model,
        auto_wrap_policy=functools.partial(
            lambda_auto_wrap_policy,
            lambda_fn=lambda m: m in model.get_fsdp_wrap_module_list(),
        ),
        process_group=None,
        sharding_strategy={
            "fsdp": ShardingStrategy.FULL_SHARD,
            "sdp": ShardingStrategy.SHARD_GRAD_OP,
        }[args.data_parallel],
        mixed_precision=MixedPrecision(
            param_dtype={
                "fp32": torch.float, "tf32": torch.float,
                "bf16": torch.bfloat16, "fp16": torch.float16,
            }[args.precision],
            reduce_dtype={
                "fp32": torch.float, "tf32": torch.float,
                "bf16": torch.bfloat16, "fp16": torch.float16,
            }[args.grad_precision or args.precision],
        ),
        device_id=torch.cuda.current_device(),
        sync_module_states=True,
        limit_all_gathers=True,
        use_orig_params=True,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
    )
    torch.cuda.synchronize()
    return model


def setup_mixed_precision(args):
    if args.precision == "tf32":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    elif args.precision in ["bf16", "fp16", "fp32"]:
        pass
    else:
        raise NotImplementedError(f"Unknown precision: {args.precision}")


def encode_prompt(prompt_batch, text_encoder, tokenizer, proportion_empty_prompts, is_train=True, max_cap_len=256):
    captions = []
    for caption in prompt_batch:
        if random.random() < proportion_empty_prompts:
            captions.append("")
        elif isinstance(caption, str):
            captions.append(caption)
        elif isinstance(caption, (list, np.ndarray)):
            captions.append(random.choice(caption) if is_train else caption[0])

    with torch.no_grad():
        text_inputs = tokenizer(
            captions,
            padding=True,
            pad_to_multiple_of=8,
            max_length=max_cap_len,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        prompt_masks = text_inputs.attention_mask
        prompt_embeds = text_encoder(
            input_ids=text_input_ids,
            attention_mask=prompt_masks,
            output_hidden_states=True,
        ).hidden_states[-2]

    return prompt_embeds, prompt_masks


def load_val_prompts(prompt_file, system_prompt):
    """Load validation prompts from JSONL file.

    Returns:
        full_prompts: list[str]  — system_prompt + raw text (for generation)
        raw_entries:  list[dict] — {text, lang, id}  (for CLIP scoring / naming)
    """
    full_prompts, raw_entries = [], []
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            text = entry.get("prompt", entry.get("text", ""))
            lang = entry.get("lang", "")
            idx = entry.get("id", len(raw_entries))
            raw_entries.append({"text": text, "lang": lang, "id": idx})
            full_prompts.append(system_prompt + text)
    return full_prompts, raw_entries


def _sanitize_prompt_for_filename(text, max_len=60):
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', text)
    text = text.strip().replace(' ', '_')
    return text[:max_len] if len(text) > max_len else text


def _compute_clip_score(image_prompt_pairs, clip_model_name, clip_weights, device, logger):
    """Compute average CLIP score. Returns None if packages unavailable."""
    try:
        import open_clip
    except ImportError:
        logger.warning("open_clip not installed, skipping CLIP score.")
        return None

    if clip_weights and os.path.exists(clip_weights):
        model, _, preprocess = open_clip.create_model_and_transforms(clip_model_name, pretrained=False)
        state_dict = torch.load(clip_weights, map_location="cpu")
        model.load_state_dict(state_dict)
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(clip_model_name, pretrained="openai")
    tokenizer = open_clip.get_tokenizer(clip_model_name)
    model = model.to(device).eval()

    all_scores = []
    batch_size = 32
    for bs in range(0, len(image_prompt_pairs), batch_size):
        batch = image_prompt_pairs[bs:bs + batch_size]
        imgs_t, texts = [], []
        for pil_img, prompt in batch:
            imgs_t.append(preprocess(pil_img))
            texts.append(prompt)
        imgs_batch = torch.stack(imgs_t).to(device)
        text_tokens = tokenizer(texts).to(device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            img_feat = model.encode_image(imgs_batch)
            txt_feat = model.encode_text(text_tokens)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            scores = (img_feat * txt_feat).sum(dim=-1)
            all_scores.extend(scores.cpu().tolist())

    del model
    torch.cuda.empty_cache()
    return float(np.mean(all_scores)) if all_scores else 0.0


def _compute_fid(generated_dir, reference_dir, device, logger):
    """Compute FID score. Returns None if packages or reference dir unavailable."""
    if not reference_dir or not os.path.isdir(reference_dir):
        return None
    try:
        from cleanfid import fid as cleanfid
        return cleanfid.compute_fid(generated_dir, reference_dir, device=torch.device(device))
    except ImportError:
        pass
    try:
        import torch_fidelity
        metrics = torch_fidelity.calculate_metrics(
            input1=generated_dir, input2=reference_dir,
            cuda=(str(device) != "cpu"), fid=True, verbose=False,
        )
        return metrics["frechet_inception_distance"]
    except ImportError:
        logger.warning("Neither cleanfid nor torch-fidelity installed, skipping FID.")
        return None


@torch.no_grad()
def validate_and_log(
    model_ema, dinov3, transport, tokenizer, text_encoder,
    dinov3_sp_mean, dinov3_sp_std, step, device, args,
    val_prompts, val_raw_entries, predictor=None, logger=None,
):
    """Generate validation images on rank 0, compute metrics, log to wandb."""
    import wandb
    from transport import Sampler

    val_start_time = time()
    model_ema.eval()
    sampler = Sampler(transport)

    z_channels = dinov3_sp_mean.shape[1]
    _resolutions = [int(r) for r in args.resol.split(",")]
    resolution = args.val_resol if args.val_resol > 0 else max(_resolutions)
    latent_h = latent_w = resolution // 16

    val_dir = os.path.join(args.results_dir, "val_images", f"step_{step:07d}")
    os.makedirs(val_dir, exist_ok=True)

    sample_fn = sampler.sample_ode(
        sampling_method="euler", num_steps=50, do_shift=True, time_shifting_factor=6.0,
    )

    gen_batch_size = args.val_batch_size
    all_pil_images = []
    wandb_images = []

    if logger:
        logger.info(f"  Generating {len(val_prompts)} images (batch_size={gen_batch_size}, latent={latent_h}x{latent_w}) ...")

    for bs in range(0, len(val_prompts), gen_batch_size):
        batch_prompts = val_prompts[bs:bs + gen_batch_size]
        cap_feats, cap_mask = encode_prompt(
            batch_prompts, text_encoder, tokenizer,
            proportion_empty_prompts=0.0, is_train=False, max_cap_len=args.max_cap_len,
        )
        noise = torch.randn(len(batch_prompts), z_channels, latent_h, latent_w, device=device)

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            z = sample_fn(noise, model_ema.forward, cap_feats=cap_feats, cap_mask=cap_mask)[-1]

        z_denorm = z.float() * (dinov3_sp_std.float() + 1e-8) + dinov3_sp_mean.float()
        if args.encode_mode == "final" and predictor is not None:
            imgs = dinov3.decode_with_predictor(z_denorm, predictor)
        else:
            imgs = dinov3.decode(z_denorm)
        imgs = (imgs + 1.0) / 2.0
        imgs.clamp_(0.0, 1.0)

        for i, img_tensor in enumerate(imgs):
            idx = bs + i
            raw = val_raw_entries[idx]
            prompt_text = raw["text"]
            safe_name = _sanitize_prompt_for_filename(prompt_text)
            filename = f"{idx:03d}_{safe_name}.png"

            pil_img = to_pil_image(img_tensor.float().cpu())
            pil_img.save(os.path.join(val_dir, filename))
            all_pil_images.append((pil_img, prompt_text))
            wandb_images.append(wandb.Image(pil_img, caption=f"[{idx}] {prompt_text}"))

        if logger:
            logger.info(f"  Validation generation: {min(bs + gen_batch_size, len(val_prompts))}/{len(val_prompts)}")

    clip_score = _compute_clip_score(
        all_pil_images, args.clip_model, args.clip_weights, device, logger,
    )
    fid_score = _compute_fid(val_dir, args.fid_reference_dir, device, logger)

    log_dict = {
        "val/images": wandb_images,
        "val/num_images": len(all_pil_images),
    }
    if clip_score is not None:
        log_dict["val/clip_score"] = clip_score
    if fid_score is not None:
        log_dict["val/fid"] = fid_score
    wandb.log(log_dict, step=step)

    val_elapsed = time() - val_start_time

    metrics_file = os.path.join(args.results_dir, "validation_metrics.txt")
    header_needed = not os.path.exists(metrics_file)
    with open(metrics_file, "a") as f:
        if header_needed:
            f.write(f"{'Step':>10s}  {'FID':>10s}  {'CLIP-Score':>12s}  {'#Images':>8s}  {'Time':>10s}\n")
            f.write("-" * 60 + "\n")
        fid_str = f"{fid_score:.4f}" if fid_score is not None else "---"
        clip_str = f"{clip_score:.4f}" if clip_score is not None else "---"
        m, s = divmod(int(val_elapsed), 60)
        f.write(f"{step:>10d}  {fid_str:>10s}  {clip_str:>12s}  {len(all_pil_images):>8d}  {m:02d}m{s:02d}s\n")

    if logger:
        logger.info(
            f"  Validation step {step}: CLIP={clip_str}, FID={fid_str}, "
            f"{len(all_pil_images)} images, {m:02d}m{s:02d}s"
        )


#############################################################################
#                         Timing Measurement                                #
#############################################################################

class TimeMeasurer:
    def __init__(self):
        self.durations = {}
        self.current_step = 0

    def end(self, name, step=None, duration=None):
        if duration is not None:
            self.durations[name] = duration
        if step is not None:
            self.current_step = step
        return self.durations.get(name, 0.0)

    def measure_scope(self, name, step=None):
        return TimerScope(self, name, step)

    def get_duration(self, name):
        return self.durations.get(name, 0.0)

    def get_all_durations(self):
        return dict(self.durations)

    def print_time_distribution(self, logger, step, global_bsz, total_time):
        if dist.get_rank() != 0:
            return

        logger.info(f"Step {step} Time Distribution:")
        stages = [
            "data_prefetch", "dino_preprocessing", "text_encoding",
            "model_forward", "model_backward", "grad_clip", "optimizer_step",
        ]
        measured_time = sum(self.get_duration(s) for s in stages)
        other_time = max(0, total_time - measured_time)

        for s in stages:
            label = s.replace("_", " ").title()
            logger.info(f"  {label}: {self.get_duration(s):.3f}s")
        logger.info(f"  Other: {other_time:.3f}s")
        logger.info(f"  Total: {total_time:.3f}s")
        logger.info(f"  Imgs/Sec: {global_bsz / total_time:.1f}")


class TimerScope:
    def __init__(self, measurer, name, step=None):
        self.measurer = measurer
        self.name = name
        self.step = step
        self.start_time = None

    def __enter__(self):
        torch.cuda.synchronize()
        self.start_time = time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        torch.cuda.synchronize()
        elapsed = time() - self.start_time
        self.measurer.end(self.name, self.step, duration=elapsed)


#############################################################################
#                                Training Loop                              #
#############################################################################

def main(args):
    assert torch.cuda.is_available(), "Training requires at least one GPU."

    distributed_init(args)

    dp_world_size = dist.get_world_size()
    dp_rank = dist.get_rank()

    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    setup_mixed_precision(args)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    # Experiment directory
    os.makedirs(args.results_dir, exist_ok=True)
    checkpoint_dir = os.path.join(args.results_dir, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    if rank == 0:
        logger = create_logger()
        logger.info(f"Experiment directory: {args.results_dir}")

        # WandB offline logging — resume-aware
        import wandb
        os.environ["WANDB_MODE"] = "offline"
        wandb_id_file = os.path.join(args.results_dir, "wandb_run_id.txt")
        if os.path.exists(wandb_id_file):
            with open(wandb_id_file) as _f:
                wandb_id = _f.read().strip()
            wandb.init(project=args.wandb_project, name=os.path.basename(args.results_dir),
                       id=wandb_id, resume="allow", dir=args.results_dir, config=args.__dict__)
        else:
            wandb.init(project=args.wandb_project, name=os.path.basename(args.results_dir),
                       dir=args.results_dir, config=args.__dict__)
            with open(wandb_id_file, "w") as _f:
                _f.write(wandb.run.id)
        logger.info(f"WandB offline run: {wandb.run.id}")

        time_measurer = TimeMeasurer()

        import datetime as _dt
        loss_log_path = os.path.join(args.results_dir, "training_loss.txt")
        loss_log_file = open(loss_log_path, "a")
        loss_log_file.write(f"\n{'='*120}\n")
        loss_log_file.write(f"Training started at {_dt.datetime.now()}\n")
        loss_log_file.write(f"{'='*120}\n")
        loss_log_file.write(
            f"{'Step':>10} | {'Loss':>12} | {'Grad Norm':>12} | "
            f"{'LR':>14} | {'Imgs/Sec':>10} | {'Secs/Step':>10} | "
            f"{'Bin Details'}\n"
        )
        loss_log_file.write(f"{'-'*120}\n")
        loss_log_file.flush()
        logger.info(f"Training loss log: {loss_log_path}")
    else:
        logger = create_logger()
        time_measurer = TimeMeasurer()
        loss_log_file = None

    # ── Load unified config ──
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config loaded from: {args.config}")
    logger.info("Training arguments: " + json.dumps(args.__dict__, indent=2))

    # ── Language model ──
    text_encoder_path = cfg["text_encoder"]["path"]
    logger.info(f"Setting-up language model: {text_encoder_path}")
    tokenizer = AutoTokenizer.from_pretrained(text_encoder_path, token=args.hf_token)
    tokenizer.padding_side = "right"

    from transformers import AutoConfig
    text_encoder_config = AutoConfig.from_pretrained(text_encoder_path, token=args.hf_token)
    cap_feat_dim = text_encoder_config.hidden_size

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if local_rank == 0:
        text_encoder = AutoModel.from_pretrained(
            text_encoder_path, dtype=torch.bfloat16, token=args.hf_token,
        ).cuda()
        logger.info("Text encoder weights loaded from disk (local_rank 0)")
    else:
        text_encoder = AutoModel.from_config(
            text_encoder_config, torch_dtype=torch.bfloat16,
        ).cuda()
    dist.barrier()
    text_encoder = setup_lm_fsdp_sync(text_encoder)

    # ── Autoencoder (z_fused) ──
    encoder_config = OmegaConf.create({"model": cfg["autoencoder"]})
    z_channels = encoder_config.model.params.ddconfig.z_channels
    logger.info(f"Autoencoder z_channels={z_channels}")

    # ── DiT model ──
    model = models.__dict__[args.model](
        in_channels=z_channels, qk_norm=args.qk_norm, cap_feat_dim=cap_feat_dim,
    )
    logger.info(f"DiT Parameters: {model.parameter_count():,}")
    model_patch_size = model.patch_size

    if args.auto_resume and args.resume is None:
        try:
            existing_checkpoints = os.listdir(checkpoint_dir)
            if len(existing_checkpoints) > 0:
                existing_checkpoints.sort()
                args.resume = os.path.join(checkpoint_dir, existing_checkpoints[-1])
        except Exception:
            pass
        if args.resume is not None:
            logger.info(f"Auto resuming from: {args.resume}")

    model_ema = deepcopy(model)
    if args.resume:
        if dp_rank == 0:
            logger.info(f"Resuming model weights from: {args.resume}")
            model.load_state_dict(torch.load(
                os.path.join(args.resume, "consolidated.00-of-01.pth"), map_location="cpu",
            ), strict=True)
            model_ema.load_state_dict(torch.load(
                os.path.join(args.resume, "consolidated_ema.00-of-01.pth"), map_location="cpu",
            ), strict=True)
    elif args.init_from:
        if dp_rank == 0:
            logger.info(f"Initializing model weights from: {args.init_from}")
            state_dict = torch.load(
                os.path.join(args.init_from, "consolidated.00-of-01.pth"), map_location="cpu",
            )
            size_mismatch_keys = []
            model_state_dict = model.state_dict()
            for k, v in state_dict.items():
                if k in model_state_dict and model_state_dict[k].shape != v.shape:
                    size_mismatch_keys.append(k)
            for k in size_mismatch_keys:
                del state_dict[k]
            del model_state_dict

            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            missing_keys_ema, unexpected_keys_ema = model_ema.load_state_dict(state_dict, strict=False)
            del state_dict
            assert set(missing_keys) == set(missing_keys_ema)
            assert set(unexpected_keys) == set(unexpected_keys_ema)
            logger.info(f"  Size mismatch keys: {size_mismatch_keys}")
            logger.info(f"  Missing keys: {missing_keys}")
            logger.info(f"  Unexpected keys: {unexpected_keys}")
    dist.barrier()

    # Activation checkpointing
    if args.checkpointing:
        checkpointing_list = list(model.get_checkpointing_wrap_module_list())
        checkpointing_list_ema = list(model_ema.get_checkpointing_wrap_module_list())
    else:
        checkpointing_list = []
        checkpointing_list_ema = []

    model = setup_fsdp_sync(model, args)
    model_ema = setup_fsdp_sync(model_ema, args)

    if args.checkpointing:
        logger.info("Applying gradient checkpointing")
        non_reentrant_wrapper = partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT,
        )
        apply_activation_checkpointing(
            model,
            checkpoint_wrapper_fn=non_reentrant_wrapper,
            check_fn=lambda submodule: submodule in checkpointing_list,
        )
        apply_activation_checkpointing(
            model_ema,
            checkpoint_wrapper_fn=non_reentrant_wrapper,
            check_fn=lambda submodule: submodule in checkpointing_list_ema,
        )

    logger.info(f"model:\n{model}\n")

    # ── Autoencoder instance ──
    encoder_config.model.params.is_train = False
    dinov3 = instantiate_from_config(encoder_config.model).cuda().eval()
    logger.info(f"Autoencoder loaded: {encoder_config.model.target}")

    # ── Stage-2 Feature Predictor (only needed for encode_mode=final) ──
    predictor = None
    if args.encode_mode == "final":
        predictor_cfg = cfg.get("feature_predictor", {})
        predictor_ckpt = predictor_cfg.get("ckpt_path", "")
        if predictor_ckpt and os.path.exists(predictor_ckpt):
            from ldm.models.dinov3_multiscale_conv_decoder import MultiScaleFeatureFusion
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "feature_predictor"))
            from models.residual_predictor import ResidualPredictorTransformer

            multi_head = predictor_cfg.get("multi_head", True)
            n_branches = len(encoder_config.model.params.get("shallow_blocks", [2, 5, 8])) if multi_head else 1
            fusion_dim = encoder_config.model.params.get("fusion_dim", 256)
            pred_model = ResidualPredictorTransformer(
                embed_dim=z_channels,
                num_layers=predictor_cfg.get("num_layers", 8),
                num_heads=predictor_cfg.get("num_heads", 12),
                mlp_ratio=predictor_cfg.get("mlp_ratio", 4.0),
                n_branches=n_branches,
                branch_dim=fusion_dim if multi_head else None,
            )
            ckpt = torch.load(predictor_ckpt, map_location="cpu")
            sd = ckpt.get("state_dict", ckpt)
            pred_sd = {k.replace("predictor.", ""): v for k, v in sd.items() if k.startswith("predictor.")}
            pred_model.load_state_dict(pred_sd, strict=True)
            pred_model = pred_model.cuda().eval()
            for p in pred_model.parameters():
                p.requires_grad = False
            predictor = {"model": pred_model, "multi_head": multi_head}
            logger.info(f"Feature predictor loaded from {predictor_ckpt} (multi_head={multi_head})")
        else:
            logger.warning("encode_mode=final but no feature_predictor configured; decoding will use final features directly.")
    else:
        logger.info("encode_mode=fused: DiT generates z_fused directly, no predictor needed.")

    # ── Latent normalization stats ──
    num_layer = encoder_config.model.params.get("num_layer", -1)
    latent_stats_path = cfg["latent_stats"]["path"]
    if latent_stats_path and os.path.exists(latent_stats_path):
        dinov3_stats = torch.load(latent_stats_path)
        stats_dim = dinov3_stats["mean"][num_layer].shape[-1]
        if stats_dim == z_channels:
            dinov3_sp_mean = dinov3_stats["mean"][num_layer][None, None, :].to(device)
            dinov3_sp_std = dinov3_stats["std"][num_layer][None, None, :].to(device)
            logger.info(f"Loaded latent stats from {latent_stats_path} (dim={stats_dim})")
        else:
            logger.warning(f"Stats dim ({stats_dim}) != z_channels ({z_channels}). Using identity normalization.")
            dinov3_sp_mean = torch.zeros(1, 1, z_channels, device=device)
            dinov3_sp_std = torch.ones(1, 1, z_channels, device=device)
    else:
        logger.warning(f"No latent stats at '{latent_stats_path}'. Using identity normalization.")
        dinov3_sp_mean = torch.zeros(1, 1, z_channels, device=device)
        dinov3_sp_std = torch.ones(1, 1, z_channels, device=device)

    # ── Optimizer ──
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, eps=1e-15, betas=(0.9, 0.95))
    if args.resume:
        with open(os.path.join(args.resume, "resume_step.txt")) as f:
            resume_step = int(f.read().strip())
        logger.info(f"Resuming from step {resume_step} (optimizer re-initialized)")
    else:
        resume_step = 0

    # ── LR Scheduler: warmup + cosine decay ──
    def lr_lambda(current_step):
        if current_step < args.warmup_steps:
            return current_step / max(1, args.warmup_steps)
        if args.max_steps <= args.warmup_steps:
            return 1.0
        progress = (current_step - args.warmup_steps) / (args.max_steps - args.warmup_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr_min_ratio = args.lr_min / args.lr
        return lr_min_ratio + (1.0 - lr_min_ratio) * cosine_decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if resume_step > 0:
        scheduler.last_epoch = resume_step
        for param_group, lr in zip(opt.param_groups, scheduler.get_last_lr()):
            param_group["lr"] = lr
        logger.info(f"LR scheduler resumed at step {resume_step}, lr={opt.param_groups[0]['lr']:.8f}")
    logger.info(
        f"LR schedule: warmup={args.warmup_steps} steps, "
        f"lr={args.lr} -> {args.lr_min} (cosine), max_steps={args.max_steps}"
    )

    # ── Parse multi-resolution settings ──
    resolutions = [int(r) for r in args.resol.split(",")]
    global_bsz_list = [int(b) for b in str(args.global_bsz).split(",")]
    micro_bsz_list = [int(b) for b in str(args.micro_bsz).split(",")]
    if len(global_bsz_list) == 1:
        global_bsz_list = global_bsz_list * len(resolutions)
    if len(micro_bsz_list) == 1:
        micro_bsz_list = micro_bsz_list * len(resolutions)
    assert len(global_bsz_list) == len(resolutions), \
        f"global_bsz count ({len(global_bsz_list)}) must match resol count ({len(resolutions)})"
    assert len(micro_bsz_list) == len(resolutions), \
        f"micro_bsz count ({len(micro_bsz_list)}) must match resol count ({len(resolutions)})"
    logger.info(f"Training resolutions: {resolutions}")

    # ── Data ──
    data_collection = {}
    for res_idx, (train_res, global_bsz, micro_bsz) in enumerate(
        zip(resolutions, global_bsz_list, micro_bsz_list)
    ):
        local_bsz = global_bsz // dp_world_size
        assert global_bsz % dp_world_size == 0, \
            f"Resolution {train_res}: global_bsz={global_bsz} must be divisible by dp_world_size={dp_world_size}."
        logger.info(f"Resolution {train_res}: global_bsz={global_bsz}, local_bsz={local_bsz}, micro_bsz={micro_bsz}")

        downsample_ratio = 16
        patch_size = downsample_ratio * model_patch_size
        max_num_patches = round((train_res / patch_size) ** 2)
        logger.info(f"Patch size: {patch_size}, max patches: {max_num_patches}")

        max_ratio = 1.0 if args.single_shape else 3.0
        crop_size_list = generate_crop_size_list(max_num_patches, patch_size, max_ratio)
        logger.info("Crop sizes:")
        for i in range(0, len(crop_size_list), 6):
            logger.info(" " + "".join([f"{f'{w} x {h}':14s}" for w, h in crop_size_list[i : i + 6]]))

        image_transform = transforms.Compose([
            transforms.Lambda(functools.partial(var_center_crop, crop_size_list=crop_size_list, random_top_k=1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), inplace=True),
        ])

        system_prompt = (
            "You are an assistant designed to generate high-quality images "
            "based on user prompts. <Prompt Start> "
        )

        data_cfg = cfg.get("data", {})
        dataset_configs = data_cfg.get("datasets", None)

        if dataset_configs:
            length_weights = data_cfg.get("length_weights", [0.1, 0.35, 0.55])
            if args.use_long_cap:
                length_weights = [0.0, 0.0, 1.0]
            logger.info(f"WebDataset mode: {len(dataset_configs)} sources, length_weights={length_weights}")
            wds_dataset, loader = build_wds_dataloader(
                dataset_configs=dataset_configs,
                image_transform=image_transform,
                batch_size=local_bsz,
                num_workers=args.num_workers,
                length_weights=length_weights,
                system_prompt=system_prompt,
                seed=args.global_seed + train_res * 100,
                epoch=0,
            )
        else:
            jsonl_path = data_cfg.get("jsonl_path", args.config)
            dataset = MyDataset(jsonl_path, item_processor=T2IItemProcessor(image_transform))
            num_samples = global_bsz * args.max_steps
            logger.info(f"JSONL Dataset: {len(dataset):,} images ({jsonl_path})")
            logger.info(f"Total samples: {num_samples:,} ({num_samples / len(dataset):.2f} epochs)")
            sampler = get_train_sampler(
                dataset, dp_rank, dp_world_size, global_bsz,
                args.max_steps, resume_step, args.global_seed + train_res * 100,
            )
            loader = DataLoader(
                dataset, batch_size=local_bsz, sampler=sampler,
                num_workers=args.num_workers, prefetch_factor=1,
                pin_memory=True, persistent_workers=True, collate_fn=dataloader_collate_fn,
            )

        transport = create_transport(
            "Linear", "velocity", None, None, None,
            snr_type=args.snr_type, mu=args.mu,
            do_shift=not args.no_shift, seq_len=(train_res // 16) ** 2,
            min_snr_gamma=args.min_snr_gamma, huber_delta=args.huber_delta,
        )
        data_collection[train_res] = {
            "loader": loader, "loader_iter": iter(loader),
            "global_bsz": global_bsz, "local_bsz": local_bsz, "micro_bsz": micro_bsz,
            "metrics": defaultdict(lambda: SmoothedValue(args.log_every)),
            "transport": transport,
        }

    model.train()
    logger.info(f"Training for {args.max_steps:,} steps...")

    # Reshape stats for spatial normalization: (1, C, 1, 1)
    dinov3_sp_mean = dinov3_sp_mean.permute(0, 2, 1).unsqueeze(-1).to(device).to(torch.bfloat16)
    dinov3_sp_std = dinov3_sp_std.permute(0, 2, 1).unsqueeze(-1).to(device).to(torch.bfloat16)

    for step in range(resume_step, args.max_steps):
        step_start_time = time()
        time_measurer.current_step = step

        for train_res, data_pack in data_collection.items():
            total_tokens = 0

            with time_measurer.measure_scope("data_prefetch", step):
                try:
                    x, caps = next(data_pack["loader_iter"])
                except StopIteration:
                    data_pack["loader_iter"] = iter(data_pack["loader"])
                    x, caps = next(data_pack["loader_iter"])
                x = [img.to(device, non_blocking=True) for img in x]

            with time_measurer.measure_scope("dino_preprocessing", step):
                encode_fn = dinov3.encode if args.encode_mode == "fused" else dinov3.encode_final_only
                with torch.no_grad():
                    if args.single_shape:
                        x = torch.stack(x, dim=0)
                        x = encode_fn(x)
                        x = (x - dinov3_sp_mean) / (dinov3_sp_std + 1e-8)
                    else:
                        size_to_idx = {}
                        for i, img in enumerate(x):
                            size_to_idx.setdefault(img.shape[-2:], []).append(i)
                        for (H, W), idxs in size_to_idx.items():
                            batch = torch.stack([x[i] for i in idxs], dim=0)
                            feats = encode_fn(batch)
                            B, D, Hf, Wf = feats.shape
                            total_tokens += Hf * Wf
                            feats = (feats - dinov3_sp_mean) / (dinov3_sp_std + 1e-8)
                            for i, fi in zip(idxs, feats):
                                x[i] = fi

            with time_measurer.measure_scope("text_encoding", step):
                with torch.no_grad():
                    cap_feats, cap_mask = encode_prompt(
                        caps, text_encoder, tokenizer,
                        args.caption_dropout_prob, args.max_cap_len,
                    )
                    token_counts = cap_mask.sum(dim=1).float()
                    mean_tokens = token_counts.mean().item()
                    std_tokens = token_counts.std(unbiased=False).item()

            loss_item = 0.0
            opt.zero_grad()

            n_loss_bins = 20
            loss_bins = torch.linspace(0.0, 1.0, n_loss_bins + 1, device="cuda")
            bin_occurrence = torch.zeros(n_loss_bins, device="cuda")
            bin_sum_loss = torch.zeros(n_loss_bins, device="cuda")

            for mb_idx in range((data_pack["local_bsz"] - 1) // data_pack["micro_bsz"] + 1):
                mb_st = mb_idx * data_pack["micro_bsz"]
                mb_ed = min((mb_idx + 1) * data_pack["micro_bsz"], data_pack["local_bsz"])
                last_mb = mb_ed == data_pack["local_bsz"]

                x_mb = x[mb_st:mb_ed]
                cap_feats_mb = cap_feats[mb_st:mb_ed]
                cap_mask_mb = cap_mask[mb_st:mb_ed]
                model_kwargs = dict(cap_feats=cap_feats_mb, cap_mask=cap_mask_mb)

                with time_measurer.measure_scope("model_forward", step):
                    with {
                        "bf16": torch.cuda.amp.autocast(dtype=torch.bfloat16),
                        "fp16": torch.cuda.amp.autocast(dtype=torch.float16),
                        "fp32": contextlib.nullcontext(),
                        "tf32": contextlib.nullcontext(),
                    }[args.precision]:
                        loss_dict = data_pack["transport"].training_losses(model, x_mb, model_kwargs)

                loss = loss_dict["loss"].sum() / data_pack["local_bsz"]
                loss_item += loss.item()

                with time_measurer.measure_scope("model_backward", step):
                    with model.no_sync() if args.data_parallel in ["sdp"] and not last_mb else contextlib.nullcontext():
                        loss.backward()

                bin_indices = torch.bucketize(loss_dict["t"].cuda(), loss_bins, right=True) - 1
                detached_loss = loss_dict["loss"].detach()
                for i in range(n_loss_bins):
                    mask = bin_indices == i
                    bin_occurrence[i] += mask.sum()
                    bin_sum_loss[i] += detached_loss[mask].sum()

            with time_measurer.measure_scope("grad_clip", step):
                grad_norm = model.clip_grad_norm_(max_norm=args.grad_clip)

            if not isinstance(grad_norm, (int, float)):
                grad_norm = grad_norm.item() if hasattr(grad_norm, 'item') else float(grad_norm)
            if not (grad_norm == grad_norm) or grad_norm == float('inf'):
                if rank == 0:
                    logger.warning(f"[Step {step + 1}] NaN/Inf grad_norm={grad_norm}, skipping optimizer step")
                opt.zero_grad()
                dist.all_reduce(bin_occurrence)
                dist.all_reduce(bin_sum_loss)
                scheduler.step()
                continue

            dist.all_reduce(bin_occurrence)
            dist.all_reduce(bin_sum_loss)

            with time_measurer.measure_scope("optimizer_step", step):
                opt.step()
                scheduler.step()

            step_total_time = time() - step_start_time

            loss_tensor = torch.tensor(loss_item, device="cuda")
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
            loss_item_global = loss_tensor.item()

            if rank == 0:
                import wandb
                wandb_dict = {
                    f"{train_res}/loss": loss_item_global,
                    f"{train_res}/grad_norm": grad_norm,
                    f"{train_res}/lr": opt.param_groups[0]["lr"],
                    "timing/total_tokens": total_tokens,
                    "timing/total_text_tokens_mean": mean_tokens,
                    "timing/total_text_tokens_std": std_tokens,
                    "timing/Imgs-Sec": data_pack["global_bsz"] / step_total_time,
                }
                for dur_name, dur_val in time_measurer.get_all_durations().items():
                    wandb_dict[f"timing/{dur_name}"] = dur_val
                for i in range(n_loss_bins):
                    if bin_occurrence[i] > 0:
                        wandb_dict[f"{train_res}/loss-bin{i+1}-{n_loss_bins}"] = (bin_sum_loss[i] / bin_occurrence[i]).item()
                wandb.log(wandb_dict, step=step)

            if (step + 1) % 100 == 0 and rank == 0:
                time_measurer.print_time_distribution(logger, step + 1, data_pack["global_bsz"], step_total_time)

            metrics = data_pack["metrics"]
            metrics["loss"].update(loss_item_global)
            metrics["grad_norm"].update(grad_norm)
            metrics["Secs/Step"].update(step_total_time)
            metrics["Imgs/Sec"].update(data_pack["global_bsz"] / step_total_time)
            for i in range(n_loss_bins):
                if bin_occurrence[i] > 0:
                    bin_avg = (bin_sum_loss[i] / bin_occurrence[i]).item()
                    metrics[f"bin_{train_res}_{i + 1:02}-{n_loss_bins}"].update(bin_avg, int(bin_occurrence[i].item()))

            if (step + 1) % args.log_every == 0:
                torch.cuda.synchronize()
                cur_loss = metrics["loss"].avg
                cur_grad = metrics["grad_norm"].avg
                cur_lr = opt.param_groups[0]["lr"]
                cur_ips = metrics["Imgs/Sec"].avg
                cur_sps = metrics["Secs/Step"].avg

                # Console: clean one-liner like feature_predictor
                print_line = (
                    f"[Step {step + 1:>8}] "
                    f"loss: {cur_loss:.6f}, "
                    f"grad_norm: {cur_grad:.4f}, "
                    f"lr: {cur_lr:.8f}, "
                    f"Imgs/Sec: {cur_ips:.1f}, "
                    f"Secs/Step: {cur_sps:.2f}"
                )
                bin_parts = []
                for i in range(n_loss_bins):
                    bk = f"bin_{train_res}_{i + 1:02}-{n_loss_bins}"
                    if bk in metrics and len(metrics[bk].deque) > 0:
                        bin_parts.append(f"b{i+1}={metrics[bk].avg:.4f}")
                if bin_parts:
                    print_line += f" | {' '.join(bin_parts)}"
                logger.info(print_line)

                # File: structured table row
                if rank == 0 and loss_log_file:
                    bin_str = " ".join(bin_parts) if bin_parts else ""
                    file_line = (
                        f"{step + 1:>10} | {cur_loss:>12.6f} | {cur_grad:>12.6f} | "
                        f"{cur_lr:>14.8f} | {cur_ips:>10.2f} | {cur_sps:>10.2f} | "
                        f"{bin_str}"
                    )
                    loss_log_file.write(file_line + "\n")
                    loss_log_file.flush()

        with time_measurer.measure_scope("ema_update", step):
            update_ema(model_ema, model)

        # ── Checkpoint saving ──
        ckpt_first = getattr(args, 'ckpt_first_step', 0)
        if (step + 1) % args.ckpt_every == 0 or (step + 1) == args.max_steps or (ckpt_first > 0 and (step + 1) == ckpt_first):
            checkpoint_path = f"{checkpoint_dir}/{step + 1:07d}"
            os.makedirs(checkpoint_path, exist_ok=True)

            with FSDP.state_dict_type(
                model, StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
            ):
                consolidated_model_state_dict = model.state_dict()
                if dist.get_rank() == 0:
                    consolidated_fn = "consolidated.00-of-01.pth"
                    torch.save(consolidated_model_state_dict, os.path.join(checkpoint_path, consolidated_fn))
            dist.barrier()
            del consolidated_model_state_dict
            logger.info(f"Saved consolidated to {checkpoint_path}.")

            with FSDP.state_dict_type(
                model_ema, StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(rank0_only=True, offload_to_cpu=True),
            ):
                consolidated_ema_state_dict = model_ema.state_dict()
                if dist.get_rank() == 0:
                    consolidated_ema_fn = "consolidated_ema.00-of-01.pth"
                    torch.save(consolidated_ema_state_dict, os.path.join(checkpoint_path, consolidated_ema_fn))
            dist.barrier()
            del consolidated_ema_state_dict
            logger.info(f"Saved consolidated_ema to {checkpoint_path}.")

            dist.barrier()

            if dist.get_rank() == 0:
                torch.save(args, os.path.join(checkpoint_path, "model_args.pth"))
                with open(os.path.join(checkpoint_path, "resume_step.txt"), "w") as f:
                    print(step + 1, file=f)
            dist.barrier()

            model.train()

    model.eval()

    if rank == 0 and loss_log_file:
        import datetime as _dt
        loss_log_file.write(f"\n{'='*120}\n")
        loss_log_file.write(f"Training ended at {_dt.datetime.now()}\n")
        loss_log_file.write(f"{'='*120}\n")
        loss_log_file.close()

    logger.info("Done!")
    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True,
                        help="Path to unified config YAML (data + autoencoder + training)")
    parser.add_argument("--results_dir", type=str, required=True)

    # All training args with hardcoded fallback defaults (overridden by config, then CLI)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--global_bsz", type=str, default=None)
    parser.add_argument("--micro_bsz", type=str, default=None)
    parser.add_argument("--resol", type=str, default=None)
    parser.add_argument("--use_long_cap", action="store_true", default=None)
    parser.add_argument("--max_cap_len", type=int, default=None)
    parser.add_argument("--global_seed", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--log_every", type=int, default=None)
    parser.add_argument("--ckpt_every", type=int, default=None)
    parser.add_argument("--ckpt_first_step", type=int, default=None)
    parser.add_argument("--master_port", type=int, default=None)
    parser.add_argument("--model_parallel_size", type=int, default=None)
    parser.add_argument("--mu", type=float, default=None)
    parser.add_argument("--data_parallel", type=str, choices=["sdp", "fsdp"], default=None)
    parser.add_argument("--checkpointing", action="store_true", default=None)
    parser.add_argument("--precision", choices=["fp32", "tf32", "fp16", "bf16"], default=None)
    parser.add_argument("--grad_precision", choices=["fp32", "fp16", "bf16"], default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr_min", type=float, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--no_auto_resume", action="store_false", dest="auto_resume")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--init_from", type=str, default=None)
    parser.add_argument("--grad_clip", type=float, default=None)
    parser.add_argument("--wd", type=float, default=None)
    parser.add_argument("--qk_norm", action="store_true", default=None)
    parser.add_argument("--caption_dropout_prob", type=float, default=None)
    parser.add_argument("--snr_type", type=str, default=None)
    parser.add_argument("--min_snr_gamma", type=float, default=None)
    parser.add_argument("--huber_delta", type=float, default=None)
    parser.add_argument("--encode_mode", type=str, choices=["fused", "final"], default=None)
    parser.add_argument("--no_shift", action="store_true", default=None)
    parser.add_argument("--single_shape", action="store_true", default=None)
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default=None)

    args = parser.parse_args()

    # Load config YAML and apply training: section as defaults
    HARDCODED_DEFAULTS = dict(
        model="NextDiT_4B_patch1", max_steps=100_000, global_bsz="256",
        micro_bsz="1", resol="512", use_long_cap=False, max_cap_len=256,
        global_seed=0, num_workers=4, log_every=100, ckpt_every=50_000,
        ckpt_first_step=0, master_port=18181, model_parallel_size=1,
        mu=0.0, data_parallel="fsdp", checkpointing=False, precision="bf16",
        grad_precision=None, lr=1e-4, lr_min=1e-5, warmup_steps=1000,
        auto_resume=True, resume=None, init_from="", grad_clip=2.0, wd=0.0,
        qk_norm=False, caption_dropout_prob=0.1, snr_type="uniform",
        min_snr_gamma=0.0, huber_delta=0.0, encode_mode="fused",
        no_shift=False, single_shape=False, hf_token=None, wandb_project="t2i",
    )

    with open(args.config, "r") as _f:
        _full_cfg = yaml.safe_load(_f)
    cfg_training = _full_cfg.get("training", {})

    for key, hardcoded in HARDCODED_DEFAULTS.items():
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            continue
        cfg_val = cfg_training.get(key)
        if cfg_val is not None:
            setattr(args, key, cfg_val)
        else:
            setattr(args, key, hardcoded)

    main(args)
