"""
DINOv3 + Multi-Scale Residual Feature Fusion + Convolutional Decoder

Extracts features from shallow DINOv3 blocks (2, 5, 8) AND the final block (11).
Shallow features are projected and added as a *residual correction* to the final
block features, preserving the DINOv3 semantic space while enriching spatial details.

Design principle (similar to ControlNet / LoRA):
    z_fused = final_features + shallow_correction
    - final_features: DINOv3 block 11 output, UNCHANGED
    - shallow_correction: learned projection of blocks [2,5,8], zero-initialized
    - At training start: z_fused = final_features (identical to original model)
    - Correction gradually grows as training progresses

Architecture:
    Encoder: DINOv3 ViT-B (frozen)
      └── shallow blocks [2, 5, 8]  → project → concat → MLP → correction (768)
      └── final block [11]          → keep as-is (768 dim, same as original)
    Residual Fusion:
      └── z_fused = final_features + shallow_correction
    Decoder: SD-style conv decoder -> [B, 3, H, W]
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

# Add dinov3 repo directory so `import dinov3` finds the inner package
DINOV3_REPO_DIR = Path(__file__).parent.parent.parent.absolute() / "dinov3"
if str(DINOV3_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(DINOV3_REPO_DIR))

from dinov3 import load_model as load_dinov3


# ── Multi-Scale Residual Feature Fusion Module ─────────────────────────
class MultiScaleFeatureFusion(nn.Module):
    """
    Residual fusion of shallow DINOv3 features onto the final block features.

    z_fused = final_features + shallow_correction

    The *final* block's features serve as the base (preserving DINOv3 semantics).
    Shallow features are projected, concatenated, and mapped to a correction
    vector that is ADDED to the base. The last linear layer is zero-initialized
    so that at training start, z_fused = final_features exactly.

    Data flow:
        shallow_0  [B, N, D] → Linear(D→fusion_dim) + GELU ──┐
        shallow_1  [B, N, D] → Linear(D→fusion_dim) + GELU ──┤ Concat
        shallow_2  [B, N, D] → Linear(D→fusion_dim) + GELU ──┘
                                                               │
                                               [B, N, fusion_dim * 3]
                                                               │
                                  Linear(fusion_dim*3 → embed_dim) + GELU
                                  Linear(embed_dim → embed_dim, ZERO INIT)
                                                               │
                                              shallow_correction [B, N, D]
                                                               │
        final [B, N, D] ──────────────────────────────── (+) ──┘
                                                          │
                                            z_fused [B, D, h_p, w_p]

    Output: [B, embed_dim, H_patches, W_patches]
    """

    def __init__(
        self,
        embed_dim: int = 768,
        n_shallow_layers: int = 3,
        fusion_dim: int = 256,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_shallow_layers = n_shallow_layers
        self.fusion_dim = fusion_dim

        # Per-shallow-layer projection: embed_dim → fusion_dim
        self.shallow_projs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, fusion_dim),
                nn.GELU(),
            )
            for _ in range(n_shallow_layers)
        ])

        # Correction MLP: fusion_dim * n_shallow → embed_dim
        # Last linear is ZERO-INITIALIZED so initial correction = 0
        concat_dim = fusion_dim * n_shallow_layers
        self.correction_mlp = nn.Sequential(
            nn.Linear(concat_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),  # zero-init below
        )

        self._init_weights()

    def _init_weights(self):
        # Standard init for all layers
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # ZERO-INIT the last linear in correction_mlp
        # This ensures: at training start, correction = 0, z_fused = final_features
        last_linear = self.correction_mlp[-1]
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)

    def forward(
        self,
        shallow_features: list,
        final_features: torch.Tensor,
        h_patches: int,
        w_patches: int,
    ) -> torch.Tensor:
        """
        Args:
            shallow_features: list of [B, N, D] tensors from shallow DINOv3 blocks
            final_features:   [B, N, D] tensor from the final DINOv3 block
            h_patches: number of patches along height
            w_patches: number of patches along width
        Returns:
            [B, embed_dim, h_patches, w_patches]
        """
        assert len(shallow_features) == self.n_shallow_layers

        # Project each shallow layer: [B, N, D] → [B, N, fusion_dim]
        projected_shallow = []
        for feat, proj in zip(shallow_features, self.shallow_projs):
            projected_shallow.append(proj(feat))

        # Concatenate shallow projections: [B, N, fusion_dim * n_shallow]
        shallow_cat = torch.cat(projected_shallow, dim=-1)

        # Compute correction: [B, N, embed_dim]  (zero at init)
        correction = self.correction_mlp(shallow_cat)

        # Residual addition: preserve DINOv3 semantics + learned correction
        z_fused = final_features + correction

        # Reshape to spatial: [B, embed_dim, h_patches, w_patches]
        B = z_fused.shape[0]
        z_fused = z_fused.permute(0, 2, 1).view(B, self.embed_dim, h_patches, w_patches)

        return z_fused


# ── Main Model ─────────────────────────────────────────────────────────
class DinoMultiScaleConvDecoder(pl.LightningModule):
    """
    DINOv3 Multi-Scale Residual Fusion + Convolutional Decoder Autoencoder.

    Key difference from DinoConvDecoder:
    - Extracts features from shallow blocks [2, 5, 8] + final block [11]
    - Shallow features add a residual correction to the final features
    - Preserves DINOv3 semantic space (DiT-friendly)
    - Zero-init: training starts identical to the original single-layer model
    """

    def __init__(
        self,
        dinoconfig,
        lossconfig,
        embed_dim=768,
        ddconfig=None,
        optconfig=None,
        # Multi-scale config
        shallow_blocks=None,       # e.g., [2, 5, 8] — blocks to extract shallow features
        fusion_dim=256,            # per-shallow-layer projection dim
        # Standard params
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

        # Load DINOv3 encoder (frozen)
        weights_path = dinoconfig.get('weights_path', 'pretrain/dinov3_vitb16.pth')
        self.encoder = load_dinov3(
            weights_path=weights_path,
            device='cpu',
            freeze=True,
        )

        # Patch size for spatial reshape
        self.patch_size = getattr(self.encoder, 'patch_size', 16)

        # The final block index: last block of the ViT (depth - 1)
        self.final_block = len(self.encoder.model.blocks) - 1

        # All blocks to extract: shallow + final
        self.all_extract_blocks = sorted(set(self.shallow_blocks + [self.final_block]))

        # Multi-scale residual feature fusion
        # shallow correction is added to final features (zero-init at start)
        self.feature_fusion = MultiScaleFeatureFusion(
            embed_dim=embed_dim,
            n_shallow_layers=len(self.shallow_blocks),
            fusion_dim=fusion_dim,
        )

        # SD-style conv decoder
        self.decoder = Decoder(**ddconfig)

        # Loss
        self.loss = instantiate_from_config(lossconfig) if is_train else None

        # Optional visualization
        if colorize_nlabels is not None:
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))

        if monitor is not None:
            self.monitor = monitor

        # Load checkpoint if provided
        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys)

        self.automatic_optimization = False

        # Print model info
        self._print_model_info()

    # ------------------------------------------------------------------
    # Frozen encoder guard
    # ------------------------------------------------------------------
    def train(self, mode: bool = True):
        """Override to keep encoder frozen in eval mode at all times."""
        super().train(mode)
        self.encoder.eval()
        return self

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _print_model_info(self):
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        fusion_params = sum(p.numel() for p in self.feature_fusion.parameters())
        decoder_params = sum(p.numel() for p in self.decoder.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        disc_params = sum(p.numel() for p in self.loss.discriminator.parameters()) if self.loss else 0

        print(f"\n{'='*60}")
        print(f"DINOv3 Multi-Scale + Conv Decoder Model Info:")
        print(f"  Encoder params  : {encoder_params:,} (frozen)")
        print(f"  Fusion params   : {fusion_params:,} (trainable)")
        print(f"  Decoder params  : {decoder_params:,} (trainable)")
        print(f"  Disc params     : {disc_params:,} (trainable)")
        print(f"  Total trainable : {trainable_params:,}")
        print(f"  Shallow blocks  : {self.shallow_blocks}")
        print(f"  Final block     : {self.final_block}")
        print(f"  Fusion dim      : {self.fusion_dim}")
        print(f"  Patch size      : {self.patch_size}")
        print(f"  Optimizer       : {self.optconfig.get('opt_type', 'adamw')}")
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
    # Image normalisation
    # ------------------------------------------------------------------
    def normalize_for_dino(self, x):
        """x: [-1, 1] -> ImageNet normalised for DINOv3 encoder."""
        x = (x + 1.0) / 2.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        return (x - mean) / std

    # ------------------------------------------------------------------
    # Encode / Decode / Forward
    # ------------------------------------------------------------------
    def encode_multiscale(self, x):
        """
        Extract multi-scale features from DINOv3 and fuse via residual addition.

        z_fused = final_features + shallow_correction

        The final block's features are the base (norm=True, same as original).
        Shallow blocks' features are projected and added as a learned correction.

        Args:
            x: DINO-normalised [B, 3, H, W], H/W divisible by patch_size.
        Returns:
            [B, embed_dim, H/ps, W/ps]  — DINOv3 features + shallow correction
        """
        B, C, H, W = x.shape
        ps = self.patch_size
        h_patches = H // ps
        w_patches = W // ps

        with torch.no_grad():
            # get_intermediate_layers returns tuple of [B, N_patches, D]
            # norm=True applies final LayerNorm to all extracted features.
            # For the final block, this matches the original encoder output exactly.
            all_features = self.encoder.model.get_intermediate_layers(
                x,
                n=self.all_extract_blocks,
                reshape=False,
                return_class_token=False,
                norm=True,
            )

        # Split into shallow features and final features
        # all_extract_blocks is sorted, final block is always last
        block_to_feat = dict(zip(self.all_extract_blocks, all_features))
        shallow_features = [block_to_feat[b] for b in self.shallow_blocks]
        final_features = block_to_feat[self.final_block]

        # Fuse: shallow projected + final unchanged → [B, z_channels, h_p, w_p]
        z = self.feature_fusion(shallow_features, final_features, h_patches, w_patches)
        return z

    def encode(self, x):
        """Alias for encode_multiscale (for NextDiT training compatibility)."""
        return self.encode_multiscale(x)

    def decode(self, z):
        """Decode latent features to images."""
        return self.decoder(z)

    def forward(self, x):
        """encode_multiscale -> decode.  x is DINO-normalised."""
        return self.decode(self.encode_multiscale(x))

    # ------------------------------------------------------------------
    # Training step (manual optimisation)
    # ------------------------------------------------------------------
    def training_step(self, batch, batch_idx):
        # Unpack input
        if isinstance(batch, dict):
            x = batch[self.image_key]
        elif isinstance(batch, (list, tuple)):
            x = batch[0] if isinstance(batch[0], torch.Tensor) else batch
        else:
            x = batch

        x_dino = self.normalize_for_dino(x)
        recon = self(x_dino)

        # Optimizers & schedulers
        ae_opt, disc_opt = self.optimizers()
        schedulers = self.lr_schedulers()
        ae_sched = schedulers[0] if schedulers else None
        disc_sched = schedulers[1] if schedulers and len(schedulers) > 1 else None

        # ---- Autoencoder loss ----
        aeloss, log_ae = self.loss(
            x, recon, 0, self.global_step,
            last_layer=self.get_last_layer(), split="train"
        )
        self.log("aeloss", aeloss, prog_bar=True)
        self.log_dict(log_ae, prog_bar=False)

        ae_opt.zero_grad()
        self.manual_backward(aeloss)
        grad_clip = self.optconfig.get('grad_clip', 0.0)
        if grad_clip > 0:
            # Clip both fusion and decoder params
            trainable = list(self.feature_fusion.parameters()) + list(self.decoder.parameters())
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        ae_opt.step()
        if ae_sched is not None:
            ae_sched.step()

        # ---- Discriminator loss ----
        discloss, log_disc = self.loss(
            x, recon, 1, self.global_step,
            last_layer=self.get_last_layer(), split="train"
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

        # Log actual step & learning rate
        actual_step = int(self.global_step // 2)
        self.log("actual_step", actual_step, on_step=True, on_epoch=False)
        self.log("lr_ae", ae_opt.param_groups[0]['lr'], on_step=True, on_epoch=False, prog_bar=True)

    # ------------------------------------------------------------------
    # Optimizer & Scheduler
    # ------------------------------------------------------------------
    def configure_optimizers(self):
        cfg = self.optconfig
        base_lr = self.learning_rate

        # ---- Decoder + Fusion optimizer ----
        opt_type = cfg.get('opt_type', 'adamw')
        betas = tuple(cfg.get('betas', [0.9, 0.99]))
        weight_decay = cfg.get('weight_decay', 0.01)

        # Both fusion module and decoder are trained
        ae_params = list(self.feature_fusion.parameters()) + list(self.decoder.parameters())
        if opt_type == 'adamw':
            opt_ae = torch.optim.AdamW(ae_params, lr=base_lr, betas=betas, weight_decay=weight_decay)
        else:
            opt_ae = torch.optim.Adam(ae_params, lr=base_lr, betas=betas)

        # ---- Discriminator optimizer ----
        disc_lr = base_lr * cfg.get('disc_lr_scale', 1.0)
        disc_betas = tuple(cfg.get('disc_betas', [0.5, 0.9]))
        opt_disc = torch.optim.Adam(
            self.loss.discriminator.parameters(),
            lr=disc_lr,
            betas=disc_betas,
        )

        # ---- LR Schedulers (cosine with linear warmup) ----
        warmup_steps = cfg.get('warmup_steps', 0)
        min_lr_ratio = cfg.get('min_lr_ratio', 0.01)
        total_steps = getattr(self.trainer, 'estimated_stepping_batches', 500000)

        def _make_scheduler(optimizer, lr):
            min_lr = lr * min_lr_ratio

            def lr_lambda(step):
                if warmup_steps > 0 and step < warmup_steps:
                    return max(1e-2, step / warmup_steps)
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                progress = min(progress, 1.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                target_lr = min_lr + (lr - min_lr) * cosine
                return target_lr / lr

            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        sched_ae = _make_scheduler(opt_ae, base_lr)
        sched_disc = _make_scheduler(opt_disc, disc_lr)

        print(f"[Optimizer] AE (fusion+decoder): {opt_type}, lr={base_lr:.2e}, betas={betas}, wd={weight_decay}")
        print(f"[Optimizer] Disc               : Adam, lr={disc_lr:.2e}, betas={disc_betas}")
        print(f"[Scheduler] Cosine warmup={warmup_steps}, min_lr_ratio={min_lr_ratio}")

        return [opt_ae, opt_disc], [sched_ae, sched_disc]

    # ------------------------------------------------------------------
    # Misc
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
            recon = self(x_dino)
            log["reconstructions"] = recon

        return log

    def to_rgb(self, x):
        if not hasattr(self, "colorize"):
            self.register_buffer("colorize", torch.randn(3, x.shape[1], 1, 1).to(x))
        x = F.conv2d(x, weight=self.colorize)
        return 2.0 * (x - x.min()) / (x.max() - x.min()) - 1.0
