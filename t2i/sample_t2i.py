"""
T2I: Sample images from a trained NextDiT model.

Supports two encoding modes via --encode_mode:
  - fused : DiT generated z_fused; decode directly.
  - final : DiT generated final-block features; decode via Stage-2 predictor.
"""

import argparse
import json
import os
import random
import socket
import sys
import time

import numpy as np
import torch

try:
    torch.is_autocast_enabled("cuda")
except TypeError:
    _orig_is_autocast_enabled = torch.is_autocast_enabled
    torch.is_autocast_enabled = lambda *args, **kwargs: _orig_is_autocast_enabled()

import torch.distributed as dist
import yaml
from torchvision.transforms.functional import to_pil_image
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, AutoModelForCausalLM
from omegaconf import OmegaConf

import models
from transport import Sampler, create_transport
from util import instantiate_from_config


SYSTEM_PROMPTS = {
    "align": (
        "You are an assistant designed to generate high-quality images "
        "with the highest degree of image-text alignment based on textual prompts. "
        "<Prompt Start> "
    ),
    "base": (
        "You are an assistant designed to generate high-quality images "
        "based on user prompts. <Prompt Start> "
    ),
    "aesthetics": (
        "You are an assistant designed to generate high-quality images "
        "with highest degree of aesthetics based on user prompts. <Prompt Start> "
    ),
    "real": (
        "You are an assistant designed to generate superior images "
        "with the superior degree of image-text alignment based on textual prompts "
        "or user prompts. <Prompt Start> "
    ),
    "4grid": (
        "You are an assistant designed to generate four high-quality images "
        "with highest degree of aesthetics arranged in 2x2 grids based on user prompts. "
        "<Prompt Start> "
    ),
    "empty": "",
    "enhance": (
        "You are an assistant designed to generate high-quality images "
        "with the highest degree of image-text alignment based on textual prompts. "
        "<Prompt Start> "
    ),
}


def generate_enhanced_prompt(
    prompt: str,
    text_encoder,
    tokenizer,
    device: str,
    max_new_tokens: int = 196,
) -> str:
    """Use the LLM to generate an enhanced, more detailed prompt."""
    input_text = (
        "You are an assistant that rewrites image generation prompts.\n"
        "Given a user prompt, rewrite it into a more detailed and concrete visual description.\n"
        "You MUST strictly preserve:\n"
        "- the main subject(s) and their roles;\n"
        "- the number of each entity (do not change counts like 'one', 'two', 'three');\n"
        "- explicit attributes (e.g. colors, sizes, poses) that appear in the user prompt;\n"
        "- explicit spatial relationships (left/right, front/behind, on top of, etc.);\n"
        "- explicit style or format constraints (e.g. '3D render', 'line art', 'photograph').\n"
        "You may only add a few plausible visual details (textures, lighting, background context) "
        "that do NOT contradict any part of the original prompt.\n"
        "Avoid repeating the same subject or action multiple times; keep the description concise.\n"
        "Do not remove or alter any constraints given in the user prompt.\n"
        "Do NOT mention the words 'User Prompt' or 'Enhanced Prompt' in your answer.\n"
        "Output only the enhanced description as one or two sentences.\n\n"
        f"User prompt: {prompt}\n"
        "Enhanced description:"
    )

    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    input_length = inputs.input_ids.shape[1]

    with torch.no_grad():
        outputs = text_encoder.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0, input_length:]
    text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    # Post-process: keep first line, remove label prefixes, deduplicate clauses
    if "\n" in text:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        text = lines[0] if lines else text

    if ":" in text[:40]:
        head, tail = text.split(":", 1)
        if any(key in head.lower() for key in ["enhanced", "description", "prompt"]):
            text = tail.strip()

    clauses = [c.strip() for c in text.split(",") if c.strip()]
    if clauses:
        seen = set()
        dedup = []
        for c in clauses:
            if c.lower() not in seen:
                seen.add(c.lower())
                dedup.append(c)
            if len(dedup) >= 4:
                break
        text = ", ".join(dedup)

    if len(text) > 256:
        truncated = text[:256]
        if " " in truncated:
            truncated = truncated.rsplit(" ", 1)[0]
        text = truncated

    return text.strip() or prompt


def encode_prompt(prompt_batch, text_encoder, tokenizer, proportion_empty_prompts, is_train=True):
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
            captions, padding=True, pad_to_multiple_of=8,
            max_length=512, truncation=True, return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        prompt_masks = text_inputs.attention_mask
        prompt_embeds = text_encoder(
            input_ids=text_input_ids.cuda(),
            attention_mask=prompt_masks.cuda(),
            output_hidden_states=True,
        ).hidden_states[-2]

    return prompt_embeds, prompt_masks


def none_or_str(value):
    if value == "None":
        return None
    return value


def parse_transport_args(parser):
    group = parser.add_argument_group("Transport arguments")
    group.add_argument("--path-type", type=str, default="Linear", choices=["Linear", "GVP", "VP"])
    group.add_argument("--prediction", type=str, default="velocity", choices=["velocity", "score", "noise"])
    group.add_argument("--loss-weight", type=none_or_str, default=None, choices=[None, "velocity", "likelihood"])
    group.add_argument("--sample-eps", type=float)
    group.add_argument("--train-eps", type=float)


def parse_ode_args(parser):
    group = parser.add_argument_group("ODE arguments")
    group.add_argument("--atol", type=float, default=1e-6)
    group.add_argument("--rtol", type=float, default=1e-3)
    group.add_argument("--reverse", action="store_true")
    group.add_argument("--likelihood", action="store_true")


def main(args, rank, master_port):
    torch.set_grad_enabled(False)

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(args.num_gpus)
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    dist.init_process_group("nccl")
    torch.cuda.set_device(rank)
    device = rank % torch.cuda.device_count()
    device_str = f"cuda:{device}"

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]

    # ── Load config ──
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    text_encoder_path = cfg["text_encoder"]["path"]
    latent_stats_path = cfg["latent_stats"]["path"]

    # ── Text encoder ──
    if dist.get_rank() == 0:
        print(f"Loading text encoder: {text_encoder_path}")

    tokenizer = AutoTokenizer.from_pretrained(text_encoder_path)
    tokenizer.padding_side = "right"

    if args.system_type == "enhance":
        text_encoder = AutoModelForCausalLM.from_pretrained(
            text_encoder_path, torch_dtype=dtype, device_map="cuda",
        ).eval()
    else:
        text_encoder = AutoModel.from_pretrained(
            text_encoder_path, torch_dtype=dtype, device_map="cuda",
        ).eval()

    cap_feat_dim = text_encoder.config.hidden_size

    # ── Autoencoder ──
    encoder_config = OmegaConf.create({"model": cfg["autoencoder"]})
    encoder_config.model.params.is_train = False
    dinov3 = instantiate_from_config(encoder_config.model).cuda().eval()
    z_channels = encoder_config.model.params.ddconfig.z_channels
    num_layer = encoder_config.model.params.get("num_layer", -1)

    # ── Feature Predictor (Stage-2, only for encode_mode=final) ──
    predictor = None
    if args.encode_mode == "final":
        predictor_cfg = cfg.get("feature_predictor", {})
        predictor_ckpt = predictor_cfg.get("ckpt_path", "")
        if predictor_ckpt and os.path.exists(predictor_ckpt):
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
            predictor = {"model": pred_model, "multi_head": multi_head}
            print(f"Feature predictor loaded from {predictor_ckpt}")
        else:
            print("WARNING: encode_mode=final but no feature_predictor configured.")
    else:
        print("encode_mode=fused: decoding z_fused directly.")

    # ── Latent stats ──
    if latent_stats_path and os.path.exists(latent_stats_path):
        dinov3_stats = torch.load(latent_stats_path)
        stats_dim = dinov3_stats["mean"][num_layer].shape[-1]
        if stats_dim == z_channels:
            dinov3_sp_mean = dinov3_stats["mean"][num_layer][None, None, :].to(device)
            dinov3_sp_std = dinov3_stats["std"][num_layer][None, None, :].to(device)
        else:
            print(f"WARNING: Stats dim ({stats_dim}) != z_channels ({z_channels}). Using identity normalization.")
            dinov3_sp_mean = torch.zeros(1, 1, z_channels, device=device)
            dinov3_sp_std = torch.ones(1, 1, z_channels, device=device)
    else:
        print("WARNING: No latent stats file. Using identity normalization (mean=0, std=1).")
        dinov3_sp_mean = torch.zeros(1, 1, z_channels, device=device)
        dinov3_sp_std = torch.ones(1, 1, z_channels, device=device)

    # ── DiT model ──
    if dist.get_rank() == 0:
        print(f"Creating DiT: {args.model} (in_channels={z_channels})")
    model = models.__dict__[args.model](
        in_channels=z_channels, qk_norm=True, cap_feat_dim=cap_feat_dim,
    )
    model.eval().to("cuda", dtype=dtype)

    if not args.debug:
        if args.direct_ckpt:
            ckpt = torch.load(args.direct_ckpt)["model"]
            model.load_state_dict(ckpt, strict=True)
        else:
            ckpt_prefix = "consolidated_ema" if args.ema else "consolidated"
            ckpt_path = os.path.join(
                args.ckpt, f"{ckpt_prefix}.{rank:02d}-of-{args.num_gpus:02d}.pth"
            )
            if dist.get_rank() == 0:
                print(f"Loading checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path)
            model.load_state_dict(ckpt, strict=True)

    # ── Sampler ──
    if args.solver == "dpm":
        transport = create_transport("Linear", "velocity")
        sampler = Sampler(transport)
    else:
        transport = create_transport(
            args.path_type, args.prediction, args.loss_weight, args.train_eps, args.sample_eps,
        )
        sampler = Sampler(transport)

    # ── Output directory ──
    sample_folder_dir = args.image_save_path
    if rank == 0:
        os.makedirs(sample_folder_dir, exist_ok=True)
        os.makedirs(os.path.join(sample_folder_dir, "images"), exist_ok=True)
        print(f"Saving .png samples at {sample_folder_dir}")
    dist.barrier()

    info_path = os.path.join(args.image_save_path, "data.json")
    if os.path.exists(info_path):
        with open(info_path, "r") as f:
            info = json.loads(f.read())
    else:
        info = []

    # ── Load captions ──
    if args.caption_path.endswith("json"):
        with open(args.caption_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    elif args.caption_path.endswith("jsonl"):
        data = []
        with open(args.caption_path, "r", encoding="utf-8") as file:
            for line in file:
                data.append(json.loads(line))
    else:
        data = []
        with open(args.caption_path, "r", encoding="utf-8") as file:
            for line in file:
                text = line.strip()
                if text:
                    data.append(text)

    neg_cap = ""
    total = len(info)
    resolution = args.resolution

    with torch.autocast("cuda", dtype):
        for res in resolution:
            for idx, item in tqdm(enumerate(data)):
                sample_id = f'{idx}_{res.split(":")[-1]}'

                if isinstance(item, str):
                    cap = item
                else:
                    if "refined_prompt" in item:
                        cap = item["refined_prompt"]
                    elif "prompt" in item:
                        cap = item["prompt"]
                    else:
                        cap = item["gpt_4_caption"]

                system_prompt = SYSTEM_PROMPTS.get(args.system_type, "")
                if args.system_type not in SYSTEM_PROMPTS:
                    raise ValueError(f"Unknown system_type: {args.system_type}")

                if args.system_type == "enhance":
                    cap = generate_enhanced_prompt(cap, text_encoder, tokenizer, device_str)
                    print(f'enhanced_cap = {cap}')

                cap = system_prompt + cap
                neg_text = system_prompt + neg_cap if neg_cap else ""

                caps_list = [cap]
                res_cat, resolution_str = res.split(":")
                res_cat = int(res_cat)

                n = len(caps_list)
                w, h = resolution_str.split("x")
                w, h = int(w), int(h)
                latent_w, latent_h = w // 16, h // 16
                z = torch.randn([1, z_channels, latent_w, latent_h], device="cuda").to(dtype)
                z = z.repeat(n * 2, 1, 1, 1)

                with torch.no_grad():
                    cap_feats, cap_mask = encode_prompt(
                        [cap] + [neg_text], text_encoder, tokenizer, 0.0, is_train=False,
                    )

                cap_mask = cap_mask.to(cap_feats.device)
                model_kwargs = dict(cap_feats=cap_feats, cap_mask=cap_mask, cfg_scale=args.cfg_scale)

                start_time = time.perf_counter()
                if args.solver == "dpm":
                    sample_fn = sampler.sample_dpm(model.forward_with_cfg, model_kwargs=model_kwargs)
                    samples = sample_fn(
                        z, steps=args.num_sampling_steps, order=2,
                        skip_type="time_uniform_flow", method="multistep",
                        flow_shift=args.time_shifting_factor,
                    )
                else:
                    sample_fn = sampler.sample_ode(
                        sampling_method=args.solver, num_steps=args.num_sampling_steps,
                        atol=args.atol, rtol=args.rtol, reverse=args.reverse,
                        time_shifting_factor=args.t_shift,
                    )
                    samples = sample_fn(z, model.forward_with_cfg, **model_kwargs)[-1]
                end_time = time.perf_counter()

                # Un-normalize and decode
                samples = samples[:1]
                B, D, H, W = samples.shape
                samples_flat = samples.reshape(B, D, H * W).permute(0, 2, 1)
                samples_flat = samples_flat * dinov3_sp_std.to(device) + dinov3_sp_mean.to(device)
                samples_spatial = samples_flat.permute(0, 2, 1).reshape(B, D, H, W)

                if args.encode_mode == "final" and predictor is not None:
                    samples = dinov3.decode_with_predictor(samples_spatial, predictor)
                else:
                    samples = dinov3.decode(samples_spatial)
                samples = (samples + 1.0) / 2.0
                samples.clamp_(0.0, 1.0)
                print(f"Sample time: {end_time - start_time:.2f}s")

                for i, (sample, cap_text) in enumerate(zip(samples, caps_list)):
                    img = to_pil_image(sample.float())
                    save_path = f"{args.image_save_path}/images/{args.solver}_{args.num_sampling_steps}_{sample_id}.png"
                    img.save(save_path)
                    info.append({
                        "caption": cap_text,
                        "image_url": save_path,
                        "resolution": f"res: {resolution_str}\ntime_shift: {args.time_shifting_factor}",
                        "solver": args.solver,
                        "num_sampling_steps": args.num_sampling_steps,
                    })

                with open(info_path, "w") as f:
                    f.write(json.dumps(info))

                total += len(samples)
                dist.barrier()

    dist.barrier()
    dist.destroy_process_group()


def find_free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config_fused.yaml",
                        help="Path to unified config YAML")
    parser.add_argument("--encode_mode", type=str, choices=["fused", "final"], default="fused",
                        help="fused: decode z_fused directly; final: decode via Stage-2 predictor")
    parser.add_argument("--cfg_scale", type=float, default=4.0)
    parser.add_argument("--num_sampling_steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--direct_ckpt", type=str, default="")
    parser.add_argument("--solver", type=str, default="euler")
    parser.add_argument("--t_shift", type=int, default=6)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--precision", type=str, choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--image_save_path", type=str, default="samples")
    parser.add_argument("--time_shifting_factor", type=float, default=1.0)
    parser.add_argument("--caption_path", type=str, default="prompts.txt")
    parser.add_argument("--resolution", type=str, default="", nargs="+")
    parser.add_argument("--system_type", type=str, default="base")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--hf_token", type=str, default=None)
    parser.add_argument("--model", type=str, default="NextDiT_4B_patch1")

    parse_transport_args(parser)
    parse_ode_args(parser)

    args = parser.parse_known_args()[0]

    master_port = find_free_port()
    assert args.num_gpus == 1, "Multi-GPU sampling is currently not supported."

    main(args, 0, master_port)
