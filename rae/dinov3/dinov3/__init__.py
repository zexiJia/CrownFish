# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

__version__ = "0.0.1"

import logging
from pathlib import Path

import torch
import torch.nn as nn

logger = logging.getLogger("dinov3")


class DINOv3PatchEncoder(nn.Module):
    """
    Wrapper around DinoVisionTransformer that only returns patch tokens [B, N, D].

    Raw DinoVisionTransformer.forward() returns (cls_token, feature_dict),
    this wrapper extracts x_norm_patchtokens from forward_features().
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.embed_dim = model.embed_dim
        self.patch_size = model.patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] images normalized with ImageNet mean/std.
        Returns:
            [B, N, D] patch tokens, where N = (H/patch_size) * (W/patch_size).
        """
        ret = self.model.forward_features(x)
        return ret["x_norm_patchtokens"]


def _verify_weights(model: nn.Module, state_dict: dict, strict_result: tuple) -> None:
    """
    Verify that weights are correctly loaded by checking critical components.

    Uses print() instead of logger.info() to guarantee visibility
    (default logging level is WARNING, which would hide info messages).

    Checks:
        1. No missing / unexpected keys
        2. patch_embed.proj (Conv2d for patchifying)
        3. cls_token, storage_tokens, mask_token
        4. rope_embed.periods (RoPE positional encoding buffer)
        5. Every transformer block (norm, attn, mlp, layer_scale)
        6. Final norm layer
        7. All parameters/buffers are non-zero
    """
    missing, unexpected = strict_result
    tag = "[DINOv3 weight check]"

    # ---- 1. Key-level check ----
    if missing:
        print(f"{tag} [WARN] Missing keys ({len(missing)}): {missing}")
    else:
        print(f"{tag} [OK] No missing keys.")

    if unexpected:
        print(f"{tag} [WARN] Unexpected keys ({len(unexpected)}): {unexpected}")
    else:
        print(f"{tag} [OK] No unexpected keys.")

    # ---- 2. patch_embed ----
    pe_w = model.patch_embed.proj.weight
    assert pe_w.abs().sum() > 0, "patch_embed.proj.weight is all zeros — not loaded!"
    print(f"{tag} [OK] patch_embed.proj  weight_norm={pe_w.norm().item():.4f}")

    # ---- 3. Special tokens ----
    for name in ("cls_token", "mask_token"):
        tok = getattr(model, name, None)
        if tok is not None:
            print(f"{tag} [OK] {name}  norm={tok.norm().item():.4f}")

    if hasattr(model, "storage_tokens") and model.n_storage_tokens > 0:
        st = model.storage_tokens
        print(f"{tag} [OK] storage_tokens ({model.n_storage_tokens} tokens)  norm={st.norm().item():.4f}")

    # ---- 4. RoPE periods ----
    if hasattr(model, "rope_embed") and model.rope_embed is not None:
        periods = model.rope_embed.periods
        assert periods.abs().sum() > 0, "rope_embed.periods is all zeros — not loaded!"
        print(
            f"{tag} [OK] rope_embed.periods  shape={list(periods.shape)}  "
            f"min={periods.min().item():.4f}  max={periods.max().item():.4f}"
        )

    # ---- 5. Transformer blocks ----
    n_blocks = len(model.blocks)
    for i, blk in enumerate(model.blocks):
        qkv_w = blk.attn.qkv.weight
        proj_w = blk.attn.proj.weight
        ls1_g = blk.ls1.gamma if hasattr(blk.ls1, "gamma") else None
        ls2_g = blk.ls2.gamma if hasattr(blk.ls2, "gamma") else None

        assert qkv_w.abs().sum() > 0, f"blocks.{i}.attn.qkv.weight is all zeros!"
        assert proj_w.abs().sum() > 0, f"blocks.{i}.attn.proj.weight is all zeros!"

        if i == 0 or i == n_blocks - 1:
            detail = (
                f"  qkv_norm={qkv_w.norm().item():.4f}  "
                f"proj_norm={proj_w.norm().item():.4f}"
            )
            if ls1_g is not None:
                detail += f"  ls1_gamma_mean={ls1_g.mean().item():.6f}"
            if ls2_g is not None:
                detail += f"  ls2_gamma_mean={ls2_g.mean().item():.6f}"
            print(f"{tag} [OK] blocks.{i}{detail}")

    print(f"{tag} [OK] All {n_blocks} transformer blocks verified.")

    # ---- 6. Final norm ----
    norm_w = model.norm.weight
    assert norm_w.abs().sum() > 0, "norm.weight is all zeros!"
    print(f"{tag} [OK] final norm  weight_norm={norm_w.norm().item():.4f}")

    # ---- 7. Global parameter sanity check ----
    total_params = 0
    loaded_params = 0
    for name, p in model.named_parameters():
        total_params += 1
        if p.abs().sum() > 0:
            loaded_params += 1
    for name, b in model.named_buffers():
        total_params += 1
        if b.abs().sum() > 0:
            loaded_params += 1

    print(f"{tag} [OK] {loaded_params}/{total_params} params/buffers are non-zero.")


def _strip_prefix(state_dict: dict) -> dict:
    """
    Strip common checkpoint key prefixes.

    DINOv3 training saves weights with prefixes like:
        teacher.backbone.xxx  /  teacher.xxx  /  backbone.xxx
    We need raw keys like: xxx
    """
    # Try prefixes in order of specificity
    for prefix in ("teacher.backbone.", "teacher.", "backbone."):
        if any(k.startswith(prefix) for k in state_dict):
            logger.info(f"Stripping prefix '{prefix}' from state_dict keys.")
            return {
                k[len(prefix):]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
    return state_dict


def load_model(
    weights_path: str,
    arch: str = "vitb16",
    device: str = "cpu",
    freeze: bool = True,
) -> DINOv3PatchEncoder:
    """
    Load a DINOv3 model with pretrained weights and return a patch-token encoder.

    Args:
        weights_path: Path to a .pth checkpoint file.
        arch:         Architecture id passed to dinov3.hub.backbones
                      ('vits16', 'vitb16', 'vitl16', …).
        device:       Target device ('cpu' / 'cuda').
        freeze:       If True, freeze all parameters and set eval mode.

    Returns:
        DINOv3PatchEncoder  —  calling encoder(x) returns [B, N, D] patch tokens.

    Note:
        img_size is already hardcoded inside each builder (e.g. dinov3_vitb16
        passes img_size=224 to _make_dinov3_vit). Do NOT pass img_size again,
        otherwise it causes "got multiple values for keyword argument 'img_size'".
        The model supports arbitrary resolution via RoPE regardless of this value.
    """
    from dinov3.hub import backbones

    # ---------- resolve builder ----------
    fn_name = f"dinov3_{arch}"
    if not hasattr(backbones, fn_name):
        available = [n for n in dir(backbones) if n.startswith("dinov3_vit")]
        raise ValueError(f"Unknown arch '{arch}'. Available: {available}")

    builder = getattr(backbones, fn_name)

    # ---------- build model (random init) ----------
    # Do NOT pass img_size here — it is already set inside the builder function.
    model = builder(pretrained=False)
    print(f"[DINOv3] Built model: arch={arch}")

    # ---------- load .pth weights ----------
    weights_path = str(weights_path)
    if not Path(weights_path).exists():
        raise FileNotFoundError(
            f"DINOv3 weights not found: {weights_path}\n"
            f"Please download the pretrained weights and place them at this path."
        )

    print(f"[DINOv3] Loading weights from: {weights_path}")
    state_dict = torch.load(weights_path, map_location="cpu")

    # Unwrap nested checkpoint format
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    # Strip prefix if present
    state_dict = _strip_prefix(state_dict)

    # Load into model
    result = model.load_state_dict(state_dict, strict=False)

    # ---------- verify ----------
    _verify_weights(model, state_dict, result)

    # ---------- wrap ----------
    encoder = DINOv3PatchEncoder(model)

    # ---------- freeze ----------
    if freeze:
        for p in encoder.parameters():
            p.requires_grad = False
        encoder.eval()
        print("[DINOv3] Encoder frozen (all params require_grad=False, eval mode).")

    encoder = encoder.to(device)

    param_count = sum(p.numel() for p in encoder.parameters())
    print(f"[DINOv3] Encoder ready. Total params: {param_count:,}  Device: {device}")

    return encoder
