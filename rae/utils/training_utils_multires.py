"""
Training utilities for multi-resolution training.

Extends the base training_utils with:
  - ValidationMetricsMultiResCallback (native-resolution evaluation)
  - Support for multi-res data module
"""

import os
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from ldm.util import instantiate_from_config
from utils.callbacks_allinone import (
    SetupCallback,
    ImageLogger_native,
    CUDACallback,
    LossLoggerCallback,
)
from utils.callbacks_multires import ValidationMetricsMultiResCallback


def setup_trainer(config, logdir, resume_checkpoint=None):
    """Setup PyTorch Lightning trainer with multi-res callbacks."""
    trainer_config = config.training.trainer
    trainer_kwargs = {
        k: v for k, v in trainer_config.items()
        if k not in ['callbacks', 'logger']
    }

    logger = _setup_logger(config, logdir)
    trainer_kwargs["logger"] = logger
    trainer_kwargs["callbacks"] = _setup_callbacks(config, logdir)

    trainer = Trainer(**trainer_kwargs)
    trainer.logdir = logdir
    return trainer


def _setup_logger(config, logdir):
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_DIR"] = logdir
    os.makedirs(logdir, exist_ok=True)

    logger_config = config.training.get("logger", {})
    if not logger_config:
        logger_config = {
            "target": "pytorch_lightning.loggers.WandbLogger",
            "params": {},
        }

    params = dict(logger_config.get("params", {}))
    params["save_dir"] = logdir
    params["offline"] = True
    params.setdefault("project", "dinov3-autoencoder")
    params.setdefault("name", os.path.basename(logdir))

    logger_config = {
        "target": logger_config.get("target", "pytorch_lightning.loggers.WandbLogger"),
        "params": params,
    }
    return instantiate_from_config(logger_config)


def _setup_callbacks(config, logdir):
    callbacks = []
    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    save_every_n_train_steps = config.training.get("save_every_n_train_steps", 20000)
    save_every_n_epochs = config.training.get("save_every_n_epochs", 1)

    # ---- Step-based checkpoints ----
    callbacks.append(instantiate_from_config({
        "target": "pytorch_lightning.callbacks.ModelCheckpoint",
        "params": {
            "dirpath": os.path.join(ckptdir, "steps"),
            "filename": "{actual_step:06.0f}",
            "verbose": True,
            "save_last": False,
            "every_n_train_steps": save_every_n_train_steps,
            "save_top_k": -1,
            "save_weights_only": True,
        },
    }))

    # ---- Epoch-based checkpoints ----
    callbacks.append(instantiate_from_config({
        "target": "pytorch_lightning.callbacks.ModelCheckpoint",
        "params": {
            "dirpath": os.path.join(ckptdir, "epochs"),
            "filename": "{epoch:03}",
            "verbose": True,
            "save_last": True,
            "every_n_epochs": save_every_n_epochs,
            "save_top_k": -1,
            "save_weights_only": True,
        },
    }))

    # ---- LR monitor ----
    callbacks.append(instantiate_from_config({
        "target": "pytorch_lightning.callbacks.LearningRateMonitor",
        "params": {"logging_interval": "step"},
    }))

    # ---- Image logger (native side-by-side) ----
    callbacks.append(instantiate_from_config({
        "target": "utils.callbacks_allinone.ImageLogger_native",
        "params": {
            "batch_frequency": 750,
            "max_images": 4,
            "clamp": True,
            "rescale": True,
        },
    }))

    # ---- Multi-resolution validation (PSNR / MSE) ----
    val_config = config.get("validation", {})
    val_image_dir = val_config.get("val_image_dir", "")
    if val_image_dir and os.path.isdir(val_image_dir):
        val_callback = ValidationMetricsMultiResCallback(
            val_image_dir=val_image_dir,
            logdir=logdir,
            ckptdir=ckptdir,
            val_every_n_steps=val_config.get("val_every_n_steps", 1000),
            num_val_images=val_config.get("num_val_images", 300),
            min_res=val_config.get("min_res", 384),
            max_res=val_config.get("max_res", 1024),
        )
        callbacks.append(val_callback)
        print(f"[Callbacks] MultiResValidation registered "
              f"(every {val_config.get('val_every_n_steps', 1000)} steps)")
    else:
        print(f"[Callbacks] WARNING: val_image_dir not found: {val_image_dir}")

    # ---- Loss logger ----
    log_every = val_config.get("log_every_n_steps", 20)
    callbacks.append(LossLoggerCallback(logdir=logdir, log_every_n_steps=log_every))

    # ---- Setup + CUDA ----
    callbacks.append(SetupCallback(logdir=logdir, ckptdir=ckptdir, cfgdir=cfgdir))
    callbacks.append(CUDACallback())

    return callbacks
