"""
DINOv3 Multi-Scale Residual Feature Fusion + Convolutional Decoder

Adapted for T2I DiT training: lets the DiT learn to generate z_fused
(= DINOv3 final features + shallow correction) instead of raw block-11 features.

Architecture:
    Encoder: DINOv3 ViT-B (frozen)
      └── shallow blocks [2, 5, 8]  → project → concat → MLP → correction (768)
      └── final block [11]          → keep as-is
    Residual Fusion:
      └── z_fused = final_features + shallow_correction   (zero-init at start)
    Decoder: SD-style conv decoder → [B, 3, H, W]

Key API:
    encode(x)  → z_fused   [B, 768, H/16, W/16]    (x is DINO-normalised)
    decode(z)  → images    [B, 3, H, W]             (output in [-1, 1])
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from ldm.modules.diffusionmodules.model import Decoder
from ldm.util import instantiate_from_config

# Ensure the local dinov3 package is importable
_DINOV3_REPO_DIR = Path(__file__).resolve().parent.parent.parent / "dinov3"
if str(_DINOV3_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_DINOV3_REPO_DIR))

# Also try the RAE's dinov3 as fallback
_RAE_DINOV3_DIR = Path(__file__).resolve().parent.parent.parent.parent / "rae" / "dinov3"
if _RAE_DINOV3_DIR.exists() and str(_RAE_DINOV3_DIR) not in sys.path:
    sys.path.append(str(_RAE_DINOV3_DIR))


# ── DINOv3 loading utilities ───────────────────────────────────────────

class DINOv3PatchEncoder(nn.Module):
    """Thin wrapper: exposes .model for get_intermediate_layers()."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.embed_dim = model.embed_dim
        self.patch_size = model.patch_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ret = self.model.forward_features(x)
        return ret["x_norm_patchtokens"]


def _load_dinov3(weights_path: str, arch: str = "vitb16", device: str = "cpu"):
    """Build DINOv3, load weights, wrap in PatchEncoder, freeze."""
    from dinov3.hub import backbones

    fn_name = f"dinov3_{arch}"
    builder = getattr(backbones, fn_name)
    model = builder(pretrained=False)

    state_dict = torch.load(weights_path, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    for prefix in ("teacher.backbone.", "teacher.", "backbone."):
        if any(k.startswith(prefix) for k in state_dict):
            state_dict = {
                k[len(prefix):]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
            break

    model.load_state_dict(state_dict, strict=False)

    encoder = DINOv3PatchEncoder(model)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    print(f"[DINOv3] Encoder loaded and frozen. "
          f"arch={arch}, embed_dim={model.embed_dim}, "
          f"params={sum(p.numel() for p in encoder.parameters()):,}")
    return encoder.to(device)


# ── Multi-Scale Residual Feature Fusion ────────────────────────────────

class MultiScaleFeatureFusion(nn.Module):
    """
    z_fused = final_features + shallow_correction

    Last linear is zero-initialised so z_fused = final_features at init.
    """

    def __init__(self, embed_dim: int = 768, n_shallow_layers: int = 3, fusion_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_shallow_layers = n_shallow_layers
        self.fusion_dim = fusion_dim

        self.shallow_projs = nn.ModuleList([
            nn.Sequential(nn.Linear(embed_dim, fusion_dim), nn.GELU())
            for _ in range(n_shallow_layers)
        ])

        concat_dim = fusion_dim * n_shallow_layers
        self.correction_mlp = nn.Sequential(
            nn.Linear(concat_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        last_linear = self.correction_mlp[-1]
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    def forward(self, shallow_features, final_features, h_patches, w_patches):
        assert len(shallow_features) == self.n_shallow_layers
        projected = [proj(feat) for feat, proj in zip(shallow_features, self.shallow_projs)]
        shallow_cat = torch.cat(projected, dim=-1)
        correction = self.correction_mlp(shallow_cat)
        z_fused = final_features + correction
        B = z_fused.shape[0]
        return z_fused.permute(0, 2, 1).view(B, self.embed_dim, h_patches, w_patches)


# ── Main Model ─────────────────────────────────────────────────────────

class DinoMultiScaleConvDecoder(pl.LightningModule):
    """
    DINOv3 Multi-Scale Residual Fusion + Conv Decoder.

    For DiT training:
        encode(x) returns z_fused  [B, 768, H/16, W/16]
        decode(z) returns images   [B, 3, H, W]
    """

    def __init__(
        self,
        dinoconfig,
        lossconfig,
        embed_dim=768,
        ddconfig=None,
        optconfig=None,
        shallow_blocks=None,
        fusion_dim=256,
        ckpt_path=None,
        ignore_keys=None,
        image_key="image",
        colorize_nlabels=None,
        monitor=None,
        is_train=True,
    ):
        super().__init__()
        ignore_keys = ignore_keys or []
        self.image_key = image_key
        self.embed_dim = embed_dim
        self.optconfig = optconfig or {}
        self.shallow_blocks = shallow_blocks or [2, 5, 8]
        self.fusion_dim = fusion_dim

        weights_path = dinoconfig.get("weights_path", "pretrain/dinov3_vitb16.pth")
        self.encoder = _load_dinov3(weights_path=weights_path, device="cpu")

        self.patch_size = getattr(self.encoder, "patch_size", 16)
        self.final_block = len(self.encoder.model.blocks) - 1
        self.all_extract_blocks = sorted(set(self.shallow_blocks + [self.final_block]))

        self.feature_fusion = MultiScaleFeatureFusion(
            embed_dim=embed_dim,
            n_shallow_layers=len(self.shallow_blocks),
            fusion_dim=fusion_dim,
        )

        self.decoder = Decoder(**ddconfig)

        self.loss = instantiate_from_config(lossconfig) if is_train else None

        if colorize_nlabels is not None:
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys)

        self.automatic_optimization = False
        self._print_model_info()

    # ------------------------------------------------------------------
    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        return self

    def _print_model_info(self):
        enc_p = sum(p.numel() for p in self.encoder.parameters())
        fus_p = sum(p.numel() for p in self.feature_fusion.parameters())
        dec_p = sum(p.numel() for p in self.decoder.parameters())
        disc_p = sum(p.numel() for p in self.loss.discriminator.parameters()) if self.loss else 0
        train_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"\n{'='*60}")
        print(f"DINOv3 Multi-Scale + Conv Decoder")
        print(f"  Encoder : {enc_p:>12,} (frozen)")
        print(f"  Fusion  : {fus_p:>12,} (trainable)")
        print(f"  Decoder : {dec_p:>12,} (trainable)")
        print(f"  Disc    : {disc_p:>12,}")
        print(f"  Trainable total: {train_p:,}")
        print(f"  Shallow blocks : {self.shallow_blocks}")
        print(f"  Final block    : {self.final_block}")
        print(f"{'='*60}\n")

    def init_from_ckpt(self, path, ignore_keys):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        for k in list(sd.keys()):
            if any(k.startswith(ik) for ik in ignore_keys):
                sd.pop(k)
        missing, unexpected = self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")
        if missing:
            print(f"  Missing keys : {len(missing)}")
        if unexpected:
            print(f"  Unexpected keys: {len(unexpected)}")

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------
    def encode_multiscale(self, x):
        """
        Args:
            x: DINO-normalised [B, 3, H, W]
        Returns:
            z_fused: [B, embed_dim, H/ps, W/ps]
        """
        B, C, H, W = x.shape
        ps = self.patch_size
        h_patches, w_patches = H // ps, W // ps

        with torch.no_grad():
            all_features = self.encoder.model.get_intermediate_layers(
                x,
                n=self.all_extract_blocks,
                reshape=False,
                return_class_token=False,
                norm=True,
            )

        block_to_feat = dict(zip(self.all_extract_blocks, all_features))
        shallow_features = [block_to_feat[b] for b in self.shallow_blocks]
        final_features = block_to_feat[self.final_block]

        return self.feature_fusion(shallow_features, final_features, h_patches, w_patches)

    def encode(self, x):
        """Alias for encode_multiscale (DiT training compatibility)."""
        return self.encode_multiscale(x)

    def encode_final_only(self, x):
        """Extract only the DINOv3 final block features (no fusion).

        For Stage-3 DiT training where DiT predicts final-block features,
        and the feature predictor (Stage 2) provides the shallow correction.
        """
        B, C, H, W = x.shape
        ps = self.patch_size
        h_patches, w_patches = H // ps, W // ps

        with torch.no_grad():
            all_features = self.encoder.model.get_intermediate_layers(
                x,
                n=[self.final_block],
                reshape=False,
                return_class_token=False,
                norm=True,
            )
        final_features = all_features[0]  # [B, N, D]
        return final_features.permute(0, 2, 1).view(B, self.embed_dim, h_patches, w_patches)

    def decode_with_predictor(self, z_final, predictor):
        """Decode from final-block features using a Stage-2 predictor.

        Pipeline: z_final → predictor → correction → z_fused → decoder → image
        Args:
            z_final: [B, D, H/ps, W/ps] final-block features
            predictor: dict with 'model' (ResidualPredictorTransformer)
                       and 'multi_head' (bool)
        """
        B, D, Hp, Wp = z_final.shape
        final_tokens = z_final.view(B, D, Hp * Wp).permute(0, 2, 1)  # [B, N, D]

        pred_out = predictor['model'](final_tokens, Hp, Wp)
        if predictor['multi_head']:
            pred_cat = torch.cat(pred_out, dim=-1)
            correction = self.feature_fusion.correction_mlp(pred_cat)
        else:
            correction = pred_out

        z_fused = final_tokens + correction  # [B, N, D]
        z_spatial = z_fused.permute(0, 2, 1).view(B, D, Hp, Wp)
        return self.decoder(z_spatial)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode_multiscale(x))

    # ------------------------------------------------------------------
    # Image normalisation (for standalone evaluation)
    # ------------------------------------------------------------------
    def normalize_for_dino(self, x):
        """x: [-1, 1] → ImageNet-normalised for DINOv3."""
        x = (x + 1.0) / 2.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    # ------------------------------------------------------------------
    # Training step (identical to autoencoder Stage 1)
    # ------------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            x = batch[self.image_key]
        elif isinstance(batch, (list, tuple)):
            x = batch[0] if isinstance(batch[0], torch.Tensor) else batch
        else:
            x = batch

        x_dino = self.normalize_for_dino(x)
        recon = self(x_dino)

        ae_opt, disc_opt = self.optimizers()
        schedulers = self.lr_schedulers()
        ae_sched = schedulers[0] if schedulers else None
        disc_sched = schedulers[1] if schedulers and len(schedulers) > 1 else None

        aeloss, log_ae = self.loss(
            x, recon, 0, self.global_step,
            last_layer=self.get_last_layer(), split="train",
        )
        self.log("aeloss", aeloss, prog_bar=True)
        self.log_dict(log_ae, prog_bar=False)
        ae_opt.zero_grad()
        self.manual_backward(aeloss)
        grad_clip = self.optconfig.get("grad_clip", 0.0)
        if grad_clip > 0:
            trainable = list(self.feature_fusion.parameters()) + list(self.decoder.parameters())
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        ae_opt.step()
        if ae_sched is not None:
            ae_sched.step()

        discloss, log_disc = self.loss(
            x, recon, 1, self.global_step,
            last_layer=self.get_last_layer(), split="train",
        )
        self.log("discloss", discloss, prog_bar=True)
        self.log_dict(log_disc, prog_bar=False)
        disc_opt.zero_grad()
        self.manual_backward(discloss)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.loss.discriminator.parameters(), grad_clip)
        disc_opt.step()
        if disc_sched is not None:
            disc_sched.step()

        actual_step = int(self.global_step // 2)
        self.log("actual_step", actual_step, on_step=True, on_epoch=False)
        self.log("lr_ae", ae_opt.param_groups[0]["lr"], on_step=True, on_epoch=False, prog_bar=True)

    # ------------------------------------------------------------------
    def configure_optimizers(self):
        cfg = self.optconfig
        base_lr = self.learning_rate
        opt_type = cfg.get("opt_type", "adamw")
        betas = tuple(cfg.get("betas", [0.9, 0.99]))
        weight_decay = cfg.get("weight_decay", 0.01)

        ae_params = list(self.feature_fusion.parameters()) + list(self.decoder.parameters())
        if opt_type == "adamw":
            opt_ae = torch.optim.AdamW(ae_params, lr=base_lr, betas=betas, weight_decay=weight_decay)
        else:
            opt_ae = torch.optim.Adam(ae_params, lr=base_lr, betas=betas)

        disc_lr = base_lr * cfg.get("disc_lr_scale", 1.0)
        disc_betas = tuple(cfg.get("disc_betas", [0.5, 0.9]))
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=disc_lr, betas=disc_betas)

        warmup_steps = cfg.get("warmup_steps", 0)
        min_lr_ratio = cfg.get("min_lr_ratio", 0.01)
        total_steps = getattr(self.trainer, "estimated_stepping_batches", 500000)

        def _make_scheduler(optimizer, lr):
            min_lr = lr * min_lr_ratio

            def lr_lambda(step):
                if warmup_steps > 0 and step < warmup_steps:
                    return max(1e-2, step / warmup_steps)
                progress = min((step - warmup_steps) / max(1, total_steps - warmup_steps), 1.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return (min_lr + (lr - min_lr) * cosine) / lr

            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        return [opt_ae, opt_disc], [_make_scheduler(opt_ae, base_lr), _make_scheduler(opt_disc, disc_lr)]

    # ------------------------------------------------------------------
    def get_last_layer(self):
        return self.decoder.conv_out.weight

    @torch.no_grad()
    def log_images(self, batch, only_inputs=False, **kwargs):
        if isinstance(batch, dict):
            x = batch[self.image_key]
        elif isinstance(batch, (list, tuple)):
            x = batch[0] if isinstance(batch[0], torch.Tensor) else batch
        else:
            x = batch
        x = x.to(self.device)
        log = {"inputs": x}
        if not only_inputs:
            x_dino = self.normalize_for_dino(x)
            log["reconstructions"] = self(x_dino)
        return log
