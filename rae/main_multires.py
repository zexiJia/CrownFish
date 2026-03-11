"""
Multi-Resolution Training Script for DINO-based Autoencoder.

Continues from a 512x512 checkpoint with multi-resolution data:
  - Native resolutions from 512 to 1024 (multiples of 16/64)
  - Center-crop for images > 1024, skip images < 512
  - Multi-resolution validation (PSNR / MSE)

Usage:
    python main_multires.py --config configs/dinov3_multiscale_conv_dec_multires.yaml
    python main_multires.py --config configs/dinov3_multiscale_conv_dec_multires.yaml --resume
    python main_multires.py --config ... --resume logs/.../checkpoints/last.ckpt
    python main_multires.py --config ... --resume 2026-02-10T06-25-45_dinov3_multiscale_conv_dec_multires
"""

import os
import argparse
import datetime
import glob
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything

from ldm.util import instantiate_from_config
from utils.training_utils_multires import setup_trainer
from utils.data_utils import create_data_module, get_dataset_info, setup_data_module


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume", type=str, default="", nargs="?", const="auto",
        help="'auto' (find latest checkpoint), .ckpt path, or logdir name",
    )
    parser.add_argument("--num_nodes", type=int, default=None)
    parser.add_argument("--logdir", type=str, default=None,
                        help="Resume from this log directory (same as --resume <logdir>)")
    return parser


def find_latest_logdir(base_logdir, cfg_name):
    """Find the best logdir to resume from.

    Prefers directories that actually contain checkpoints over empty ones
    created by failed/interrupted runs.
    """
    if not os.path.isdir(base_logdir):
        return None
    pattern = f"*_{cfg_name}"
    matches = sorted(glob.glob(os.path.join(base_logdir, pattern)))
    exact = os.path.join(base_logdir, cfg_name)
    if os.path.isdir(exact) and exact not in matches:
        matches.append(exact)
    if not matches:
        return None

    # Prefer directories that have checkpoints (not empty logdirs from failed runs)
    with_ckpt = [
        d for d in matches
        if os.path.isdir(os.path.join(d, "checkpoints"))
        and (os.path.exists(os.path.join(d, "checkpoints", "last.ckpt"))
             or glob.glob(os.path.join(d, "checkpoints", "step_*.ckpt")))
    ]
    if with_ckpt:
        latest = with_ckpt[-1]
        print(f"[Resume] Found logdir with checkpoints: {latest}")
    else:
        latest = matches[-1]
        print(f"[Resume] Found existing logdir (no checkpoints): {latest}")
    return latest


def _infer_logdir_from_ckpt(ckpt_path):
    """Infer logdir from a checkpoint path like .../logs/<logdir>/checkpoints/xxx.ckpt"""
    ckpt_path = os.path.abspath(ckpt_path)
    parent = os.path.dirname(ckpt_path)
    if os.path.basename(parent) == "steps":
        parent = os.path.dirname(parent)
    if os.path.basename(parent) == "checkpoints":
        logdir = os.path.dirname(parent)
        if os.path.isdir(logdir):
            return logdir
    return None


def _step_ckpt_key(p):
    n = os.path.basename(p).replace("step_", "").replace(".ckpt", "")
    return int(n) if n.isdigit() else 0


def find_resume_checkpoint(logdir, resume_arg):
    if not resume_arg:
        return None
    if resume_arg not in ("auto",) and os.path.isfile(resume_arg):
        print(f"[Resume] Using explicit checkpoint: {resume_arg}")
        return resume_arg

    ckptdir = os.path.join(logdir, "checkpoints")
    last_ckpt = os.path.join(ckptdir, "last.ckpt")
    if os.path.exists(last_ckpt):
        print(f"[Resume] Found last.ckpt: {last_ckpt}")
        return last_ckpt

    epoch_last = os.path.join(ckptdir, "epochs", "last.ckpt")
    if os.path.exists(epoch_last):
        print(f"[Resume] Found epoch last.ckpt: {epoch_last}")
        return epoch_last

    step_ckpts = sorted(glob.glob(os.path.join(ckptdir, "step_*.ckpt")))
    if step_ckpts:
        latest = step_ckpts[-1]
        print(f"[Resume] Found latest step checkpoint: {latest}")
        return latest

    steps_dir = os.path.join(ckptdir, "steps")
    if os.path.isdir(steps_dir):
        step_ckpts = sorted(glob.glob(os.path.join(steps_dir, "*.ckpt")), key=_step_ckpt_key)
        if step_ckpts:
            latest = step_ckpts[-1]
            print(f"[Resume] Found latest step checkpoint: {latest}")
            return latest
    print(f"[Resume] No checkpoint found in {ckptdir}, training from scratch.")
    return None


def _resolve_logdir(resume_arg, base_logdir, cfg_name, fallback_timestamp):
    """Resolve the log directory based on the resume argument.

    Supports:
      - ""  (empty)        -> create new logdir
      - "auto"             -> find latest logdir with checkpoints
      - explicit .ckpt     -> infer logdir from checkpoint path
      - logdir name/path   -> use directly
    """
    if not resume_arg:
        return os.path.join(base_logdir, f"{fallback_timestamp}_{cfg_name}")

    # Case 1: explicit .ckpt file -> infer logdir from path
    if resume_arg != "auto" and os.path.isfile(resume_arg):
        inferred = _infer_logdir_from_ckpt(resume_arg)
        if inferred:
            print(f"[Resume] Inferred logdir from checkpoint: {inferred}")
            return inferred

    # Case 2: explicit directory path or logdir name
    if resume_arg != "auto":
        if os.path.isdir(resume_arg):
            print(f"[Resume] Using explicit logdir: {resume_arg}")
            return resume_arg
        candidate = os.path.join(base_logdir, resume_arg)
        if os.path.isdir(candidate):
            print(f"[Resume] Using explicit logdir: {candidate}")
            return candidate

    # Case 3: "auto" mode or fallthrough
    logdir = find_latest_logdir(base_logdir, cfg_name)
    if logdir is not None:
        return logdir

    return os.path.join(base_logdir, f"{fallback_timestamp}_{cfg_name}")


def main():
    parser = get_parser()
    args = parser.parse_args()

    config = OmegaConf.load(args.config)

    if args.num_nodes is not None:
        config.training.trainer.num_nodes = args.num_nodes
        print(f"Overriding num_nodes to {args.num_nodes}")

    cfg_name = os.path.splitext(os.path.basename(args.config))[0]
    base_logdir = config.training.logdir
    now = os.environ.get(
        "TRAINING_TIMESTAMP",
        datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S"),
    )

    resume_arg = args.resume if args.resume is not None else ""

    logdir = _resolve_logdir(resume_arg, base_logdir, cfg_name, now)

    os.makedirs(logdir, exist_ok=True)
    print(f"Log directory: {logdir}")

    seed_everything(args.seed)

    # ---- Data ----
    print("Creating multi-resolution data module...")
    data_module = create_data_module(config.data)
    data_module = setup_data_module(data_module)
    get_dataset_info(data_module)

    # ---- Model ----
    print("Creating model...")
    model = instantiate_from_config(config.model)

    # Load initial weights from 512 checkpoint (cold-start only)
    init_weight = config.model.get("init_weight", None)
    if init_weight and os.path.exists(init_weight) and not resume_arg:
        print(f"Loading initial weights from 512 checkpoint: {init_weight}")
        try:
            checkpoint = torch.load(init_weight, map_location='cpu')
            sd = checkpoint.get('state_dict', checkpoint)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            print(f"  Loaded! Missing: {len(missing)}, Unexpected: {len(unexpected)}")
            if missing:
                print(f"  Missing keys (first 10): {missing[:10]}")
        except Exception as e:
            print(f"  Error loading weights: {e}")

    # Learning rate
    base_lr = config.model.base_learning_rate
    accumulate = config.training.get("accumulate_grad_batches", 1)
    if config.training.get("scale_lr", False):
        devices = config.training.trainer.devices
        num_nodes = config.training.trainer.get("num_nodes", 1)
        batch_size = config.data.params.batch_size
        model.learning_rate = accumulate * devices * num_nodes * batch_size * base_lr
        print(f"Scaled LR: {model.learning_rate:.2e}  "
              f"(base={base_lr:.2e} x {devices} GPUs x {num_nodes} nodes x bs={batch_size} x accum={accumulate})")
    else:
        model.learning_rate = base_lr
    print(f"Learning rate: {model.learning_rate:.2e}")

    # ---- Trainer ----
    trainer = setup_trainer(config, logdir)

    # ---- Resume ----
    ckpt_path = find_resume_checkpoint(logdir, resume_arg)

    # ---- Train ----
    print("Starting multi-resolution training...")
    try:
        if ckpt_path:
            print(f"Resuming from: {ckpt_path}")
            trainer.fit(model, data_module, ckpt_path=ckpt_path)
        else:
            trainer.fit(model, data_module)
    except KeyboardInterrupt:
        print("Training interrupted by user")
    except Exception as e:
        print(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()
