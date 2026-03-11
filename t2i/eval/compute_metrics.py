#!/usr/bin/env python3
"""
Compute FID and CLIP Score for generated images.

FID:        Measures distributional similarity between generated and reference images.
CLIP Score: Measures image-text alignment using CLIP embeddings.

Dependencies:
    pip install torch-fidelity clean-fid open_clip_torch pillow tqdm

Usage:
    # FID + CLIP Score
    python eval/compute_metrics.py \
        --generated_dir outputs/my_experiment \
        --reference_dir /path/to/reference/images \
        --prompt_file eval/prompts/eval_300_zh_en.jsonl

    # CLIP Score only (no reference images needed)
    python eval/compute_metrics.py \
        --generated_dir outputs/my_experiment \
        --prompt_file eval/prompts/eval_300_zh_en.jsonl \
        --skip_fid
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


def collect_generated_images(generated_dir: str) -> List[Path]:
    """Collect all generated PNG images, supporting both flat and nested layouts."""
    gen_dir = Path(generated_dir)
    images = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        images.extend(gen_dir.rglob(ext))
    images = sorted(set(images))
    # Filter out grid images
    images = [p for p in images if "grid" not in p.name.lower()]
    return images


def collect_generated_with_prompts(generated_dir: str, prompt_file: str) -> List[Tuple[Path, str]]:
    """Match generated images to prompts.

    Supports three layouts (checked in order):
      1. prompts.json in generated_dir (flat output from --flat-output mode)
      2. Nested: generated_dir/00000/<res>/samples/00000.png
      3. Flat fallback: match sorted images to sorted prompts
    """
    gen_dir = Path(generated_dir)

    prompts_json = gen_dir / "prompts.json"
    if prompts_json.exists():
        with open(prompts_json, "r", encoding="utf-8") as f:
            records = json.load(f)
        pairs = []
        for rec in records:
            img_path = gen_dir / rec["file"]
            if img_path.exists():
                pairs.append((img_path, rec["prompt"]))
        if pairs:
            return pairs

    prompts = load_prompts(prompt_file)
    pairs = []

    for idx, prompt_text in enumerate(prompts):
        prompt_dir = gen_dir / f"{idx:05d}"
        if prompt_dir.exists():
            sample_images = sorted(prompt_dir.rglob("*.png"))
            sample_images = [p for p in sample_images if "grid" not in p.name.lower()]
            if sample_images:
                pairs.append((sample_images[0], prompt_text))
                continue

    if pairs:
        return pairs

    all_images = collect_generated_images(generated_dir)
    if len(all_images) >= len(prompts):
        for img, prompt_text in zip(all_images[:len(prompts)], prompts):
            pairs.append((img, prompt_text))
    else:
        for img in all_images:
            idx = len(pairs)
            prompt_text = prompts[idx] if idx < len(prompts) else ""
            pairs.append((img, prompt_text))

    return pairs


def load_prompts(prompt_file: str) -> List[str]:
    prompts = []
    with open(prompt_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if isinstance(entry, dict):
                    for key in ("prompt", "refined_prompt", "caption", "text"):
                        if key in entry:
                            prompts.append(str(entry[key]))
                            break
                else:
                    prompts.append(str(entry))
            except json.JSONDecodeError:
                prompts.append(line)
    return prompts


def compute_fid(generated_dir: str, reference_dir: str, device: str = "cuda") -> float:
    """Compute FID using clean-fid."""
    try:
        from cleanfid import fid as cleanfid
        score = cleanfid.compute_fid(generated_dir, reference_dir, device=torch.device(device))
        return score
    except ImportError:
        pass

    try:
        import torch_fidelity
        metrics = torch_fidelity.calculate_metrics(
            input1=generated_dir,
            input2=reference_dir,
            cuda=(device == "cuda"),
            fid=True,
            verbose=True,
        )
        return metrics["frechet_inception_distance"]
    except ImportError:
        print("ERROR: Install clean-fid or torch-fidelity:  pip install clean-fid torch-fidelity")
        sys.exit(1)


def compute_clip_score(
    image_prompt_pairs: List[Tuple[Path, str]],
    model_name: str = "RN50-quickgelu",
    pretrained: str = "openai",
    local_weights: str = None,
    device: str = "cuda",
    batch_size: int = 32,
) -> float:
    """Compute average CLIP score between images and their prompts."""
    try:
        import open_clip
    except ImportError:
        print("ERROR: Install open_clip:  pip install open_clip_torch")
        sys.exit(1)

    if local_weights and Path(local_weights).exists():
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=False)
        state_dict = torch.load(local_weights, map_location="cpu")
        model.load_state_dict(state_dict)
        print(f"  Loaded CLIP weights from local: {local_weights}")
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
    tokenizer = open_clip.get_tokenizer(model_name)
    model = model.to(device).eval()

    all_scores = []

    for batch_start in tqdm(range(0, len(image_prompt_pairs), batch_size), desc="CLIP Score"):
        batch = image_prompt_pairs[batch_start:batch_start + batch_size]
        images_tensor = []
        texts = []

        for img_path, prompt in batch:
            try:
                img = Image.open(img_path).convert("RGB")
                images_tensor.append(preprocess(img))
                texts.append(prompt)
            except Exception as e:
                print(f"  Skipping {img_path}: {e}")
                continue

        if not images_tensor:
            continue

        images_batch = torch.stack(images_tensor).to(device)
        text_tokens = tokenizer(texts).to(device)

        with torch.no_grad(), torch.cuda.amp.autocast():
            image_features = model.encode_image(images_batch)
            text_features = model.encode_text(text_tokens)

            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Per-pair cosine similarity
            scores = (image_features * text_features).sum(dim=-1)
            all_scores.extend(scores.cpu().tolist())

    if not all_scores:
        return 0.0

    mean_score = float(np.mean(all_scores))
    return mean_score


def main():
    parser = argparse.ArgumentParser(description="Compute FID and CLIP Score for generated images")
    parser.add_argument("--generated_dir", type=str, required=True,
                        help="Directory containing generated images")
    parser.add_argument("--reference_dir", type=str, default=None,
                        help="Directory containing reference images (required for FID)")
    parser.add_argument("--prompt_file", type=str, default=None,
                        help="JSONL file with prompts (required for CLIP Score)")
    parser.add_argument("--skip_fid", action="store_true",
                        help="Skip FID computation")
    parser.add_argument("--skip_clip", action="store_true",
                        help="Skip CLIP Score computation")
    parser.add_argument("--clip_model", type=str, default="RN50-quickgelu",
                        help="CLIP model name for open_clip")
    parser.add_argument("--clip_pretrained", type=str, default="openai",
                        help="CLIP pretrained weights")
    parser.add_argument("--clip_weights", type=str, default=None,
                        help="Local path to CLIP state_dict (skip download)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", type=str, default=None,
                        help="Save results to this JSON file")
    args = parser.parse_args()

    results = {}

    # FID
    if not args.skip_fid:
        if args.reference_dir is None:
            print("WARNING: --reference_dir not provided, skipping FID. Use --skip_fid to suppress this warning.")
        else:
            print(f"\n{'='*60}")
            print(f"Computing FID")
            print(f"  Generated : {args.generated_dir}")
            print(f"  Reference : {args.reference_dir}")
            print(f"{'='*60}")
            fid_score = compute_fid(args.generated_dir, args.reference_dir, device=args.device)
            results["fid"] = fid_score
            print(f"\n  FID = {fid_score:.4f}")

    # CLIP Score
    if not args.skip_clip:
        if args.prompt_file is None:
            print("WARNING: --prompt_file not provided, skipping CLIP Score. Use --skip_clip to suppress.")
        else:
            print(f"\n{'='*60}")
            print(f"Computing CLIP Score")
            print(f"  Generated : {args.generated_dir}")
            print(f"  Prompts   : {args.prompt_file}")
            print(f"  Model     : {args.clip_model} ({args.clip_pretrained})")
            print(f"{'='*60}")
            pairs = collect_generated_with_prompts(args.generated_dir, args.prompt_file)
            print(f"  Matched {len(pairs)} image-prompt pairs")
            clip_score = compute_clip_score(
                pairs,
                model_name=args.clip_model,
                pretrained=args.clip_pretrained,
                local_weights=args.clip_weights,
                device=args.device,
                batch_size=args.batch_size,
            )
            results["clip_score"] = clip_score
            results["clip_model"] = f"{args.clip_model}/{args.clip_pretrained}"
            results["num_pairs"] = len(pairs)
            print(f"\n  CLIP Score = {clip_score:.4f}")

    # Summary
    print(f"\n{'='*60}")
    print("Results Summary:")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:20s} = {v:.4f}")
        else:
            print(f"  {k:20s} = {v}")
    print(f"{'='*60}")

    # Save
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
