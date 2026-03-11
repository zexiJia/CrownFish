"""
Multi-Resolution WebDataset Data Module.

Training data pipeline:
  - Filter: skip images with min(H, W) < min_res (default 384)
  - If max(H, W) > 1024: center crop so both H, W <= 1024
  - Snap both H, W to the nearest multiple of `bucket_step` (default 64)
    to form a finite set of resolution buckets.
  - Buffer-based batching: images with the same bucket share a buffer;
    when a buffer reaches `batch_size`, emit the batch.

All resolutions are guaranteed to be multiples of 16 (since bucket_step
is itself a multiple of 16), which is required by DINOv3 patch_size=16.
"""

import io
import os
import glob
import random
import logging
from typing import List

import torch
from torch.utils.data import DataLoader, IterableDataset
import pytorch_lightning as pl
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

try:
    import webdataset as wds
    HAS_WEBDATASET = True
except ImportError:
    HAS_WEBDATASET = False
    print("Warning: webdataset not installed. Run: pip install webdataset")

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "gif", "bmp"}


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGBA":
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3])
        return bg
    elif image.mode != "RGB":
        return image.convert("RGB")
    return image


def collect_tar_files(data_paths: List[str]) -> List[str]:
    all_tars = []
    for path in data_paths:
        path = path.strip()
        if not path:
            continue
        if os.path.isdir(path):
            tars = sorted(glob.glob(os.path.join(path, "*.tar")))
            all_tars.extend(tars)
            logger.info(f"Found {len(tars)} tar files in {path}")
        elif "*" in path or "?" in path:
            tars = sorted(glob.glob(path))
            all_tars.extend(tars)
        elif path.endswith(".tar") and os.path.exists(path):
            all_tars.append(path)
        else:
            logger.warning(f"Path not found: {path}")
    return all_tars


def snap_to_bucket(value: int, bucket_step: int, lo: int, hi: int) -> int:
    """Snap *value* to the nearest multiple of *bucket_step* within [lo, hi]."""
    v = round(value / bucket_step) * bucket_step
    return max(lo, min(hi, v))


# ---------------------------------------------------------------
# Multi-Resolution WebDataset
# ---------------------------------------------------------------
class WebDatasetMultiRes(IterableDataset):
    """
    WebDataset that yields images at their native resolution (quantised to
    *bucket_step* multiples) and batches images of the **same** resolution
    together using an internal buffer.

    Each ``__next__`` call returns a tensor of shape ``[B, 3, H, W]`` where
    all images in that mini-batch share the same ``(H, W)``.
    """

    def __init__(
        self,
        tar_files: List[str],
        batch_size: int = 4,
        min_res: int = 384,
        max_res: int = 1024,
        bucket_step: int = 64,
        shuffle_buffer: int = 10000,
        epoch_length: int = 100000,
    ):
        super().__init__()
        self.tar_files = tar_files
        self.batch_size = batch_size
        self.min_res = min_res
        self.max_res = max_res
        self.bucket_step = bucket_step
        self.shuffle_buffer = shuffle_buffer
        self.epoch_length = epoch_length

        assert bucket_step % 16 == 0, "bucket_step must be a multiple of 16"

        logger.info(
            f"WebDatasetMultiRes: {len(tar_files)} tars, "
            f"res=[{min_res},{max_res}], bucket_step={bucket_step}, "
            f"batch_size={batch_size}"
        )

    # ---- image decode --------------------------------------------------
    def _decode_image(self, sample):
        for key in sample:
            ext = key.split(".")[-1].lower() if "." in key else key.lower()
            if ext in IMAGE_EXTENSIONS:
                try:
                    data = sample[key]
                    if isinstance(data, bytes):
                        return to_rgb(Image.open(io.BytesIO(data)))
                except Exception:
                    continue
        return None

    # ---- per-image transform -------------------------------------------
    def _process_image(self, image: Image.Image):
        """
        Returns (tensor [3, H, W], (H, W) bucket key) or None.
        """
        W, H = image.size  # PIL convention: (W, H)

        # Skip too-small images
        if min(H, W) < self.min_res:
            return None

        # Center-crop if any dimension exceeds max_res
        if H > self.max_res or W > self.max_res:
            crop_h = min(H, self.max_res)
            crop_w = min(W, self.max_res)
            image = TF.center_crop(image, (crop_h, crop_w))
            H, W = crop_h, crop_w

        # Snap to bucket grid
        H_b = snap_to_bucket(H, self.bucket_step, self.min_res, self.max_res)
        W_b = snap_to_bucket(W, self.bucket_step, self.min_res, self.max_res)

        # Resize to bucket resolution (high-quality Lanczos)
        image = image.resize((W_b, H_b), Image.LANCZOS)

        # To tensor and normalise to [-1, 1]
        tensor = TF.to_tensor(image)                       # [0, 1]
        tensor = TF.normalize(tensor, [0.5]*3, [0.5]*3)    # [-1, 1]
        return tensor, (H_b, W_b)

    # ---- iterator with buffered batching -------------------------------
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        worker_id = 0 if worker_info is None else worker_info.id

        tar_files = self.tar_files.copy()
        random.seed(42 + worker_id)
        random.shuffle(tar_files)

        dataset = (
            wds.WebDataset(
                tar_files, shardshuffle=True, resampled=True,
                nodesplitter=wds.split_by_node,
                handler=wds.warn_and_continue,
            )
            .shuffle(self.shuffle_buffer)
        )

        # Per-bucket buffers: key = (H, W), value = list of tensors
        buffers = {}
        count = 0

        for sample in dataset:
            image = self._decode_image(sample)
            if image is None:
                continue

            result = self._process_image(image)
            if result is None:
                continue

            tensor, bucket_key = result
            buf = buffers.setdefault(bucket_key, [])
            buf.append(tensor)

            # Emit batch when a bucket is full
            if len(buf) >= self.batch_size:
                batch = torch.stack(buf[:self.batch_size])
                buffers[bucket_key] = buf[self.batch_size:]
                yield batch
                count += 1
                if count >= self.epoch_length:
                    return

        # Flush remaining buffers (drop incomplete batches in training is fine)

    def __len__(self):
        return self.epoch_length


# ---------------------------------------------------------------
# Collate — identity (batches are pre-formed inside the dataset)
# ---------------------------------------------------------------
def _identity_collate(batch):
    """The dataset already yields stacked tensors; just pass through."""
    # DataLoader wraps the single tensor in a list of length 1
    if isinstance(batch, list) and len(batch) == 1:
        return batch[0]
    return batch


# ---------------------------------------------------------------
# Lightning DataModule
# ---------------------------------------------------------------
class DataModuleMultiResWebDataset(pl.LightningDataModule):
    """Multi-resolution WebDataset data module."""

    def __init__(
        self,
        data_paths: List[str],
        batch_size: int = 4,
        min_res: int = 384,
        max_res: int = 1024,
        bucket_step: int = 64,
        num_workers: int = 8,
        shuffle_buffer: int = 10000,
        epoch_length: int = 100000000,
        # Unused but kept for config compatibility
        val_image_dir: str = None,
        num_val_images: int = 100,
    ):
        super().__init__()
        if not HAS_WEBDATASET:
            raise ImportError("webdataset required: pip install webdataset")

        self.data_paths = data_paths
        self.batch_size = batch_size
        self.min_res = min_res
        self.max_res = max_res
        self.bucket_step = bucket_step
        self.num_workers = num_workers
        self.shuffle_buffer = shuffle_buffer
        self.epoch_length = epoch_length

        self.tar_files = collect_tar_files(data_paths)
        logger.info(f"Total tar files: {len(self.tar_files)}")
        if not self.tar_files:
            raise ValueError(f"No tar files found in: {data_paths}")

    def prepare_data(self):
        pass

    def setup(self, stage=None):
        self.train_dataset = WebDatasetMultiRes(
            tar_files=self.tar_files,
            batch_size=self.batch_size,
            min_res=self.min_res,
            max_res=self.max_res,
            bucket_step=self.bucket_step,
            shuffle_buffer=self.shuffle_buffer,
            epoch_length=self.epoch_length,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=None,          # dataset already yields stacked batches
            num_workers=self.num_workers,
            pin_memory=True,
            collate_fn=_identity_collate,
        )

    def val_dataloader(self):
        return None
