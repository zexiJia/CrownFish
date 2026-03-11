"""Training utilities for setup and configuration"""

import os
from omegaconf import OmegaConf
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

from ldm.util import instantiate_from_config
from utils.callbacks_allinone import (
    SetupCallback,
    ImageLogger,
    ImageLogger_native,
    CUDACallback,
    ValidationMetricsCallback,
    LossLoggerCallback,
)


def setup_trainer(config, logdir, resume_checkpoint=None):
    """Setup PyTorch Lightning trainer with callbacks"""

    # Trainer configuration
    trainer_config = config.training.trainer
    trainer_kwargs = {
        k: v for k, v in trainer_config.items()
        if k not in ['callbacks', 'logger']
    }

    # NOTE: gradient clipping is handled manually inside model.training_step()
    # via optconfig.grad_clip, since automatic_optimization=False.

    # Setup logger (WandB offline)
    logger = setup_logger(config, logdir)
    trainer_kwargs["logger"] = logger

    # Setup callbacks (includes ValidationMetricsCallback)
    callbacks = setup_callbacks(config, logdir)
    trainer_kwargs["callbacks"] = callbacks

    trainer = Trainer(**trainer_kwargs)
    trainer.logdir = logdir

    return trainer


def setup_logger(config, logdir):
    """Setup WandB offline logger.

    IMPORTANT for DDP: the save_dir must exist on all ranks BEFORE
    the logger is created, otherwise trainer.log_dir broadcast will
    fail with an NCCL error.
    """
    # Force offline mode via environment (belt-and-suspenders)
    os.environ["WANDB_MODE"] = "offline"
    os.environ["WANDB_DIR"] = logdir

    # Ensure save_dir exists on every rank before WandB touches it
    os.makedirs(logdir, exist_ok=True)

    logger_config = config.training.get("logger", {})
    if not logger_config:
        logger_config = {
            "target": "pytorch_lightning.loggers.WandbLogger",
            "params": {}
        }

    # Always override save_dir to the dynamically resolved logdir
    # (YAML may contain a stale or relative path that differs per rank)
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


def setup_callbacks(config, logdir):
    """Setup training callbacks including validation metrics"""

    callbacks = []
    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    save_every_n_train_steps = config.training.get("save_every_n_train_steps", 20000)
    save_every_n_epochs = config.training.get("save_every_n_epochs", 1)
    image_logger_type = config.training.get("image_logger_type", "native")

    # ---- Step-based checkpoints ----
    step_checkpoint_config = {
        "target": "pytorch_lightning.callbacks.ModelCheckpoint",
        "params": {
            "dirpath": os.path.join(ckptdir, "steps"),
            "filename": "{actual_step:06.0f}",
            "verbose": True,
            "save_last": False,
            "every_n_train_steps": save_every_n_train_steps,
            "save_top_k": -1,
            "save_weights_only": True
        }
    }
    callbacks.append(instantiate_from_config(step_checkpoint_config))

    # ---- Epoch-based checkpoints ----
    epoch_checkpoint_config = {
        "target": "pytorch_lightning.callbacks.ModelCheckpoint",
        "params": {
            "dirpath": os.path.join(ckptdir, "epochs"),
            "filename": "{epoch:03}",
            "verbose": True,
            "save_last": True,
            "every_n_epochs": save_every_n_epochs,
            "save_top_k": -1,
            "save_weights_only": True
        }
    }
    callbacks.append(instantiate_from_config(epoch_checkpoint_config))

    # ---- Learning rate monitor ----
    lr_monitor_config = {
        "target": "pytorch_lightning.callbacks.LearningRateMonitor",
        "params": {
            "logging_interval": "step"
        }
    }
    callbacks.append(instantiate_from_config(lr_monitor_config))

    # ---- Image logger ----
    if image_logger_type == "native":
        image_logger_config = {
            "target": "utils.callbacks_allinone.ImageLogger_native",
            "params": {
                "batch_frequency": 750,
                "max_images": 4,
                "clamp": True,
                "rescale": True
            }
        }
    else:
        image_logger_config = {
            "target": "utils.callbacks_allinone.ImageLogger",
            "params": {
                "batch_frequency": 750,
                "max_images": 4,
                "clamp": True,
                "rescale": True
            }
        }
    callbacks.append(instantiate_from_config(image_logger_config))

    # ---- Validation metrics callback (PSNR / MSE / FID) ----
    val_config = config.get("validation", {})
    val_image_dir = val_config.get("val_image_dir", "")
    if val_image_dir and os.path.isdir(val_image_dir):
        resolution = config.data.get("params", {}).get("resolution", 512)
        val_callback = ValidationMetricsCallback(
            val_image_dir=val_image_dir,
            logdir=logdir,
            ckptdir=ckptdir,
            val_every_n_steps=val_config.get("val_every_n_steps", 1000),
            num_val_images=val_config.get("num_val_images", 100),
            resolution=resolution,
        )
        callbacks.append(val_callback)
        print(f"[Callbacks] ValidationMetrics registered (every {val_config.get('val_every_n_steps', 1000)} steps)")
    else:
        print(f"[Callbacks] WARNING: val_image_dir not found or not set, skipping ValidationMetrics")

    # ---- Loss logger (training_loss.txt) ----
    val_config = config.get("validation", {})
    log_every_n_steps = val_config.get("log_every_n_steps", 20)
    callbacks.append(LossLoggerCallback(logdir=logdir, log_every_n_steps=log_every_n_steps))
    print(f"[Callbacks] LossLogger registered (every {log_every_n_steps} steps)")

    # ---- Setup callback ----
    setup_callback_config = {
        "target": "utils.callbacks_allinone.SetupCallback",
        "params": {
            "logdir": logdir,
            "ckptdir": ckptdir,
            "cfgdir": cfgdir
        }
    }
    callbacks.append(instantiate_from_config(setup_callback_config))

    # ---- CUDA callback ----
    cuda_callback_config = {
        "target": "utils.callbacks_allinone.CUDACallback"
    }
    callbacks.append(instantiate_from_config(cuda_callback_config))

    return callbacks
