"""
WebDataset loader for tar-based image-text datasets.

Each tar sample contains:
    {id}.jpg
    {id}.txt_en_long   {id}.txt_en_mid   {id}.txt_en_short
    {id}.txt_zh_long    {id}.txt_zh_mid    {id}.txt_zh_short

During training, one of the 6 caption variants is randomly chosen per sample,
respecting configurable length weights (short / mid / long).
"""

import glob
import io
import logging
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import webdataset as wds
from PIL import Image
from torch.utils.data import DataLoader, IterableDataset

logger = logging.getLogger(__name__)

CAPTION_KEYS = [
    "txt_en_short", "txt_zh_short",
    "txt_en_mid",   "txt_zh_mid",
    "txt_en_long",  "txt_zh_long",
]

# length_weights maps to (short, mid, long); each length has 2 variants (en, zh)
DEFAULT_LENGTH_WEIGHTS = [0.1, 0.35, 0.55]  # short, mid, long


def _get_tar_urls(data_dir: str, max_retries: int = 5, retry_delay: float = 10.0) -> List[str]:
    """Discover all .tar files under data_dir, sorted for reproducibility.

    Retries on failure to tolerate transient CephFS mount issues.
    """
    pattern = os.path.join(data_dir, "*.tar")
    for attempt in range(max_retries):
        if not os.path.isdir(data_dir):
            logger.warning(
                f"Directory not accessible: {data_dir} "
                f"(attempt {attempt + 1}/{max_retries}), retrying in {retry_delay}s ..."
            )
            time.sleep(retry_delay)
            continue
        urls = sorted(glob.glob(pattern))
        if urls:
            return urls
        logger.warning(
            f"No .tar files found in {data_dir} "
            f"(attempt {attempt + 1}/{max_retries}), retrying in {retry_delay}s ..."
        )
        time.sleep(retry_delay)
    raise FileNotFoundError(
        f"No .tar files found in {data_dir} after {max_retries} attempts. "
        f"Check that the directory exists and the filesystem is mounted."
    )


def _pick_caption(sample: dict, length_weights: List[float]) -> str:
    """Randomly pick one of the 6 caption variants from a decoded sample."""
    length_idx = random.choices(range(3), weights=length_weights, k=1)[0]
    lang = random.choice(["en", "zh"])
    length_name = ["short", "mid", "long"][length_idx]
    key = f"txt_{lang}_{length_name}"
    text = sample.get(key, "")
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text.strip()


def _decode_sample(sample: dict) -> Optional[dict]:
    """Decode a raw webdataset sample into (image_bytes, caption_dict)."""
    img_bytes = None
    captions = {}
    for key, value in sample.items():
        if key == "jpg" or key == "jpeg" or key == "png":
            img_bytes = value
        elif key.startswith("txt_"):
            if isinstance(value, bytes):
                captions[key] = value.decode("utf-8", errors="replace").strip()
            else:
                captions[key] = str(value).strip()
        elif key == "__key__":
            captions["__key__"] = value
    if img_bytes is None:
        return None
    return {"image_bytes": img_bytes, **captions}


class WdsT2IDataset(IterableDataset):
    """
    Multi-source WebDataset that samples from multiple tar directories
    with configurable per-dataset weights (equal by default).

    Args:
        dataset_configs: list of dicts, each with keys:
            - path: directory containing .tar files
            - name: display name
            - weight: sampling weight (default 1.0)
        image_transform: torchvision transform for the PIL image
        length_weights: [short_w, mid_w, long_w] for caption selection
        system_prompt: prepended to every caption
        seed: base random seed
        epoch: current epoch (for shuffling)
    """

    def __init__(
        self,
        dataset_configs: List[Dict],
        image_transform,
        length_weights: Optional[List[float]] = None,
        system_prompt: str = "",
        seed: int = 0,
        epoch: int = 0,
    ):
        super().__init__()
        self.image_transform = image_transform
        self.length_weights = length_weights or DEFAULT_LENGTH_WEIGHTS
        self.system_prompt = system_prompt
        self.seed = seed
        self.epoch = epoch

        self.sources = []
        for cfg in dataset_configs:
            urls = _get_tar_urls(cfg["path"])
            self.sources.append({
                "name": cfg.get("name", os.path.basename(cfg["path"])),
                "urls": urls,
                "weight": cfg.get("weight", 1.0),
            })
            logger.info(f"  Dataset '{self.sources[-1]['name']}': {len(urls)} tars, weight={self.sources[-1]['weight']}")

        total_w = sum(s["weight"] for s in self.sources)
        self.source_probs = [s["weight"] / total_w for s in self.sources]

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    @staticmethod
    def _warn_and_continue(exn):
        """Handler for WebDataset: log warning and skip corrupted/empty shards."""
        logger.warning(f"WebDataset: skipping bad shard/sample: {exn}")
        return True

    def _make_pipeline(self, urls: List[str], shuffle_buffer: int = 2000) -> wds.WebDataset:
        rng = random.Random(self.seed + self.epoch)
        urls_shuffled = list(urls)
        rng.shuffle(urls_shuffled)

        pipeline = (
            wds.WebDataset(
                urls_shuffled,
                shardshuffle=True,
                nodesplitter=wds.split_by_node,
                workersplitter=wds.split_by_worker,
                empty_check=False,
                handler=self._warn_and_continue,
            )
            .shuffle(shuffle_buffer, rng=rng)
        )
        return pipeline

    def __iter__(self):
        pipelines = []
        iters = []
        for src in self.sources:
            p = self._make_pipeline(src["urls"])
            pipelines.append(p)
            iters.append(iter(p))

        exhausted = [False] * len(iters)

        while not all(exhausted):
            src_idx = random.choices(range(len(self.sources)), weights=self.source_probs, k=1)[0]

            if exhausted[src_idx]:
                available = [i for i, e in enumerate(exhausted) if not e]
                if not available:
                    break
                src_idx = random.choice(available)

            try:
                raw_sample = next(iters[src_idx])
            except StopIteration:
                exhausted[src_idx] = True
                continue
            except Exception as e:
                logger.warning(f"WebDataset iter error on source '{self.sources[src_idx]['name']}': {e}")
                continue

            decoded = _decode_sample(raw_sample)
            if decoded is None:
                continue

            try:
                img = Image.open(io.BytesIO(decoded["image_bytes"]))
                if img.mode != "RGB":
                    if img.mode == "RGBA":
                        bg = Image.new("RGB", img.size, (255, 255, 255))
                        bg.paste(img, mask=img.split()[3])
                        img = bg
                    else:
                        img = img.convert("RGB")
                img = self.image_transform(img)
            except Exception:
                continue

            caption = _pick_caption(decoded, self.length_weights)
            if not caption:
                caption = ""
            text = self.system_prompt + caption

            yield img, text


def build_wds_dataloader(
    dataset_configs: List[Dict],
    image_transform,
    batch_size: int,
    num_workers: int = 4,
    length_weights: Optional[List[float]] = None,
    system_prompt: str = "",
    seed: int = 0,
    epoch: int = 0,
) -> Tuple[WdsT2IDataset, DataLoader]:
    """Convenience builder that returns (dataset, dataloader)."""
    dataset = WdsT2IDataset(
        dataset_configs=dataset_configs,
        image_transform=image_transform,
        length_weights=length_weights,
        system_prompt=system_prompt,
        seed=seed,
        epoch=epoch,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=_collate_fn,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return dataset, loader


def _collate_fn(samples):
    images = [s[0] for s in samples]
    captions = [s[1] for s in samples]
    return images, captions
