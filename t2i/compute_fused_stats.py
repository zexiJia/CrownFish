#!/usr/bin/env python3
"""
Compute per-channel mean/std statistics for z_fused latent features.

Uses the trained Stage-1 multi-scale autoencoder to encode images into z_fused
(= DINOv3 final features + shallow correction), then computes per-channel
mean and std across all spatial positions and all images.

Output format (compatible with train_t2i.py stats loading):
    {"mean": Tensor[1, embed_dim], "std": Tensor[1, embed_dim]}

The DiT training code indexes stats as:
    dinov3_stats["mean"][num_layer]   where num_layer defaults to -1
Since we store shape [1, embed_dim], index -1 and 0 both give the z_fused stats.

Usage:
    python compute_fused_stats.py \
        --autoencoder_config configs/config.yaml \
        --image_dir /path/to/images \
        --output_path pre-trained/dinov3_fused_stats.pt \
        --resolution 512 \
        --batch_size 16
"""

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from omegaconf import OmegaConf

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from util import instantiate_from_config


def build_transform(resolution: int):
    return transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(resolution),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def collect_image_paths(image_dir: str, extensions=(".jpg", ".jpeg", ".png", ".webp", ".bmp")):
    image_dir = Path(image_dir)
    paths = []
    for ext in extensions:
        paths.extend(image_dir.glob(f"*{ext}"))
        paths.extend(image_dir.glob(f"*{ext.upper()}"))
    paths = sorted(set(paths))
    print(f"[Data] Found {len(paths)} images in {image_dir}")
    return paths


@torch.no_grad()
def compute_fused_stats(
    autoencoder,
    image_paths,
    transform,
    batch_size=16,
    device="cuda",
    max_images=-1,
):
    """
    Compute per-channel mean and std of z_fused using Welford's online algorithm.

    Returns:
        mean: Tensor[1, embed_dim]
        std:  Tensor[1, embed_dim]
    """
    embed_dim = autoencoder.embed_dim

    if max_images > 0:
        image_paths = image_paths[:max_images]

    count = torch.zeros(1, dtype=torch.float64)
    running_mean = torch.zeros(1, embed_dim, dtype=torch.float64)
    running_m2 = torch.zeros(1, embed_dim, dtype=torch.float64)

    num_batches = (len(image_paths) + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(num_batches), desc="Computing z_fused stats"):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(image_paths))

        images = []
        for path in image_paths[start:end]:
            try:
                img = Image.open(path).convert("RGB")
                images.append(transform(img))
            except Exception as e:
                print(f"  Skipping {path}: {e}")
                continue

        if not images:
            continue

        batch = torch.stack(images).to(device)

        # encode() returns z_fused: [B, embed_dim, H/16, W/16]
        z_fused = autoencoder.encode(batch)
        B, D, H, W = z_fused.shape

        # Flatten spatial dims: [B*H*W, D]
        flat = z_fused.permute(0, 2, 3, 1).reshape(-1, D).to(dtype=torch.float64, device="cpu")

        batch_count = flat.shape[0]
        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)

        total_count = count[0] + batch_count
        delta = batch_mean - running_mean[0]

        running_mean[0] = running_mean[0] + delta * batch_count / total_count
        running_m2[0] = (
            running_m2[0]
            + batch_var * batch_count
            + delta ** 2 * count[0] * batch_count / total_count
        )
        count[0] = total_count

    final_mean = running_mean.float()
    final_std = (running_m2 / count.unsqueeze(1)).sqrt().float()

    print(f"\n[Stats] Computed over {int(count[0].item())} tokens")
    print(f"[Stats] Shape: mean={final_mean.shape}, std={final_std.shape}")
    print(f"  mean range: [{final_mean.min():.4f}, {final_mean.max():.4f}]")
    print(f"  std  range: [{final_std.min():.4f}, {final_std.max():.4f}]")

    return final_mean, final_std


def main():
    parser = argparse.ArgumentParser(description="Compute z_fused latent statistics")
    parser.add_argument("--autoencoder_config", type=str, required=True,
                        help="Path to autoencoder config YAML")
    parser.add_argument("--image_dir", type=str, required=True,
                        help="Directory containing images")
    parser.add_argument("--output_path", type=str, required=True,
                        help="Output path for the stats .pt file")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_images", type=int, default=-1,
                        help="Max images to use (-1 = all)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    print(f"[Model] Loading autoencoder from: {args.autoencoder_config}")
    import yaml
    with open(args.autoencoder_config) as f:
        raw_cfg = yaml.safe_load(f)
    if "autoencoder" in raw_cfg:
        config = OmegaConf.create({"model": raw_cfg["autoencoder"]})
    else:
        config = OmegaConf.create(raw_cfg)
    config.model.params.is_train = False
    autoencoder = instantiate_from_config(config.model).to(args.device).eval()
    print(f"[Model] Loaded, embed_dim={autoencoder.embed_dim}")

    image_paths = collect_image_paths(args.image_dir)
    if not image_paths:
        raise RuntimeError(f"No images found in {args.image_dir}")

    transform = build_transform(args.resolution)

    mean, std = compute_fused_stats(
        autoencoder, image_paths, transform,
        batch_size=args.batch_size,
        device=args.device,
        max_images=args.max_images,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mean": mean, "std": std}, output_path)
    print(f"\n[Done] Saved to: {output_path}")
    print(f"  mean: {mean.shape}, std: {std.shape}")
    print(f"\n  Use with: --latent_stats_path {output_path}")


if __name__ == "__main__":
    main()
