"""
Multi-Resolution Validation Callback.

Evaluates the autoencoder at **native resolution** (rounded to multiples of 16):
  - Images with min(H, W) < 384 are skipped.
  - Images with max(H, W) > 1024 are center-cropped so both sides <= 1024.
  - H, W are rounded to the nearest multiple of 16.
  - Reports per-image and average PSNR / MSE.
  - Saves side-by-side [original | reconstruction] images.

Multi-node safety:
  - Validation (inference + metrics + image saving + logging) runs on rank 0 ONLY.
  - Checkpoint saving runs on rank 0 ONLY.
  - A distributed barrier synchronises all ranks after validation + save.
  - Image collection at init is rank-0-only to avoid redundant I/O.
"""

import os
import math
import glob
import random
import datetime
import numpy as np
from PIL import Image

import torch
import torchvision
import torchvision.transforms.functional as TF
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.utilities import rank_zero_only

try:
    import wandb
except ImportError:
    wandb = None


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def _snap16(v: int) -> int:
    """Round *v* down to the nearest multiple of 16."""
    return (v // 16) * 16


def compute_psnr(img1, img2, max_val=2.0):
    """PSNR for images in [-1, 1] range."""
    mse = torch.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * math.log10(max_val) - 10 * math.log10(mse.item())


def compute_mse(img1, img2):
    return torch.mean((img1 - img2) ** 2).item()


def _get_actual_step(trainer, pl_module):
    num_opts = (
        len(trainer.optimizers)
        if hasattr(trainer, 'optimizers') and trainer.optimizers
        else 1
    )
    return pl_module.global_step // max(num_opts, 1)


def _is_rank_zero() -> bool:
    """Check if current process is global rank 0 (works before DDP init)."""
    # torchrun sets RANK env var; fallback to 0 for single-process runs
    return int(os.environ.get("RANK", "0")) == 0


# ---------------------------------------------------------------
# Multi-Resolution Validation Callback
# ---------------------------------------------------------------
class ValidationMetricsMultiResCallback(Callback):
    """
    Every *val_every_n_steps* training steps, run validation on a fixed set of
    images at their **native resolution** (snapped to 16-multiples).

    Metrics: PSNR, MSE (computed per-image, then averaged).
    Saves side-by-side original|reconstruction pairs.

    All validation work (inference, metrics, image/log saving, checkpoint)
    is performed on **rank 0 only**.  Other ranks simply wait at a barrier.
    """

    def __init__(
        self,
        val_image_dir: str,
        logdir: str,
        ckptdir: str,
        val_every_n_steps: int = 1000,
        num_val_images: int = 300,
        min_res: int = 384,
        max_res: int = 1024,
    ):
        super().__init__()
        self.val_image_dir = val_image_dir
        self.logdir = logdir
        self.ckptdir = ckptdir
        self.val_every_n_steps = val_every_n_steps
        self.num_val_images = num_val_images
        self.min_res = min_res
        self.max_res = max_res
        self.last_val_step = -1

        # Only rank 0 scans the filesystem to collect val images.
        # Non-rank-0 processes keep an empty list — they never run validation.
        if _is_rank_zero():
            self.val_images = self._collect_val_images()
            print(f"[MultiResVal] {len(self.val_images)} images from {val_image_dir}")
        else:
            self.val_images = []

    # ---- collect images (rank 0 only) ----------------------------------
    def _collect_val_images(self):
        exts = ['*.jpg', '*.jpeg', '*.png', '*.webp']
        all_imgs = []
        for ext in exts:
            all_imgs.extend(glob.glob(os.path.join(self.val_image_dir, ext)))
        if not all_imgs:
            print(f"[MultiResVal] WARNING: no images in {self.val_image_dir}")
            return []

        # Filter by resolution
        valid = []
        for path in sorted(all_imgs):
            try:
                with Image.open(path) as img:
                    W, H = img.size
                if min(H, W) >= self.min_res:
                    valid.append(path)
            except Exception:
                continue

        print(f"[MultiResVal] {len(valid)}/{len(all_imgs)} images pass min_res={self.min_res} filter")

        random.seed(42)
        if len(valid) > self.num_val_images:
            valid = random.sample(valid, self.num_val_images)
        return sorted(valid)

    # ---- load & preprocess one image -----------------------------------
    def _load_image(self, path):
        """
        Load image, crop if needed, snap to 16-multiples, return tensor.

        Returns:
            tensor [3, H, W] in [-1, 1], or None on failure.
        """
        try:
            img = Image.open(path).convert('RGB')
        except Exception as e:
            print(f"[MultiResVal] Error loading {path}: {e}")
            return None

        W, H = img.size

        # Center-crop if any dimension > max_res
        if H > self.max_res or W > self.max_res:
            crop_h = min(H, self.max_res)
            crop_w = min(W, self.max_res)
            img = TF.center_crop(img, (crop_h, crop_w))
            H, W = crop_h, crop_w

        # Snap to multiples of 16
        H16 = _snap16(H)
        W16 = _snap16(W)
        if H16 < self.min_res or W16 < self.min_res:
            return None

        # Resize (tiny change, usually 0-15 pixels)
        if (W, H) != (W16, H16):
            img = img.resize((W16, H16), Image.LANCZOS)

        tensor = TF.to_tensor(img)
        tensor = TF.normalize(tensor, [0.5]*3, [0.5]*3)
        return tensor

    # ---- run validation (rank 0 only) ----------------------------------
    def _run_validation(self, trainer, pl_module):
        """Run full validation loop.  Called ONLY on rank 0."""
        if not self.val_images:
            return

        actual_step = _get_actual_step(trainer, pl_module)
        print(f"\n{'='*70}")
        print(f"  Multi-Res Validation @ step {actual_step}  ({len(self.val_images)} images)")
        print(f"{'='*70}")

        pl_module.eval()
        device = pl_module.device

        psnr_list = []
        mse_list = []
        resolution_info = []

        step_dir = os.path.join(self.logdir, "val_images_multires", f"step_{actual_step:08d}")
        os.makedirs(step_dir, exist_ok=True)

        wandb_samples = []

        with torch.no_grad():
            for i, img_path in enumerate(self.val_images):
                img_tensor = self._load_image(img_path)
                if img_tensor is None:
                    continue

                H, W = img_tensor.shape[1], img_tensor.shape[2]
                x = img_tensor.unsqueeze(0).to(device)

                # Encode + Decode
                x_dino = pl_module.normalize_for_dino(x)
                recon = pl_module(x_dino)
                recon = torch.clamp(recon, -1., 1.)

                # Metrics
                psnr_val = compute_psnr(x, recon)
                mse_val = compute_mse(x, recon)
                psnr_list.append(psnr_val)
                mse_list.append(mse_val)
                resolution_info.append((H, W, psnr_val, mse_val))

                # Save side-by-side
                orig_01 = (x[0].cpu() + 1.0) / 2.0
                recon_01 = (recon[0].cpu() + 1.0) / 2.0
                concat = torch.cat([orig_01, recon_01], dim=2)  # side-by-side
                img_name = os.path.basename(img_path)
                fname = f"{i:03d}_{H}x{W}_{img_name}"
                torchvision.utils.save_image(concat, os.path.join(step_dir, fname))

                # WandB samples (first 8)
                if i < 8 and wandb is not None:
                    np_concat = (concat.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
                    wandb_samples.append(
                        wandb.Image(
                            Image.fromarray(np_concat),
                            caption=f"step{actual_step}_{H}x{W}_{img_name}",
                        )
                    )

                if (i + 1) % 50 == 0:
                    print(f"  Processed {i+1}/{len(self.val_images)} images ...")

        # Aggregate metrics
        avg_psnr = float(np.mean(psnr_list)) if psnr_list else 0
        avg_mse = float(np.mean(mse_list)) if mse_list else 0

        # Per-resolution summary
        res_groups = {}
        for H, W, p, m in resolution_info:
            # Group by shorter side
            short_side = min(H, W)
            if short_side < 448:
                group = "~384"
            elif short_side < 576:
                group = "~512"
            elif short_side < 832:
                group = "~768"
            else:
                group = "~1024"
            res_groups.setdefault(group, []).append((p, m))

        print(f"\n  Multi-Res Validation Results (step {actual_step}, {len(psnr_list)} images):")
        print(f"    Overall PSNR : {avg_psnr:.4f} dB")
        print(f"    Overall MSE  : {avg_mse:.6f}")
        for grp in sorted(res_groups):
            vals = res_groups[grp]
            gp = np.mean([v[0] for v in vals])
            gm = np.mean([v[1] for v in vals])
            print(f"    [{grp:>5}] PSNR={gp:.4f} dB, MSE={gm:.6f}  ({len(vals)} imgs)")
        print(f"    Images saved to: {step_dir}")
        print(f"{'='*70}\n")

        # Append to log file (single file, rank 0 only)
        metrics_path = os.path.join(self.logdir, "validation_metrics_multires.txt")
        with open(metrics_path, "a") as f:
            f.write(
                f"step={actual_step}, psnr={avg_psnr:.4f}, mse={avg_mse:.6f}, "
                f"num_images={len(psnr_list)}\n"
            )

        # PL logging (rank 0 only)
        pl_module.log("val_mr/psnr", avg_psnr, prog_bar=True, rank_zero_only=True)
        pl_module.log("val_mr/mse", avg_mse, prog_bar=True, rank_zero_only=True)

        # WandB (rank 0 only)
        if wandb is not None and wandb.run is not None:
            wandb_log = {
                "val_mr/psnr": avg_psnr,
                "val_mr/mse": avg_mse,
                "val_mr/actual_step": actual_step,
            }
            if wandb_samples:
                wandb_log["val_mr/samples"] = wandb_samples
            wandb.log(wandb_log, step=pl_module.global_step)

        pl_module.train()
        return avg_psnr, avg_mse

    # ---- checkpoint saving (all ranks must call — PL uses collectives) ---
    def _save_checkpoint(self, trainer, pl_module):
        """
        Save checkpoint.  ALL ranks must call this method because
        trainer.save_checkpoint() internally uses strategy.broadcast()
        which is a DDP collective.  Only rank 0 actually writes the file.
        """
        actual_step = _get_actual_step(trainer, pl_module)
        ckpt_path = os.path.join(self.ckptdir, f"step_{actual_step:08d}.ckpt")
        trainer.save_checkpoint(ckpt_path)

        # Only rank 0 handles the symlink
        if trainer.global_rank == 0:
            print(f"  Checkpoint saved: {ckpt_path}")
            last_path = os.path.join(self.ckptdir, "last.ckpt")
            if os.path.islink(last_path):
                os.unlink(last_path)
            elif os.path.exists(last_path):
                os.remove(last_path)
            try:
                os.symlink(os.path.basename(ckpt_path), last_path)
            except OSError:
                import shutil
                shutil.copy2(ckpt_path, last_path)

    # ---- hook ----------------------------------------------------------
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        actual_step = _get_actual_step(trainer, pl_module)
        should_validate = (
            (actual_step <= 1 and self.last_val_step < 0)
            or (
                actual_step > 0
                and actual_step % self.val_every_n_steps == 0
                and actual_step != self.last_val_step
            )
        )
        if should_validate:
            self.last_val_step = actual_step

            # --- Rank 0 only: run validation ---
            if trainer.global_rank == 0:
                self._run_validation(trainer, pl_module)

            # --- All ranks: wait for rank 0 to finish validation ---
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

            # --- All ranks: save checkpoint (PL collective, only rank 0 writes) ---
            self._save_checkpoint(trainer, pl_module)
