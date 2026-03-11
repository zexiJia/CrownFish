<div align="center">

# 🐠 CrownFish

**The first pure DINO representation diffusion model for high-quality visual generation.**

</div>

## 🌟 Highlights

- **🚫 No VAE**: Completely eliminates the Variational Autoencoder bottleneck. Instead, we operate directly in DINOv3's rich, semantic representation space.
- **🧠 Representation Autoencoder (RAE)**: A novel multi-scale residual fusion architecture that fuses shallow and deep DINOv3 features with zero-initialized correction, enabling lossless reconstruction from representation space back to pixel space.
- **⚡ 4B DiT**: A powerful 4-billion-parameter NextDiT Transformer backbone with 3D RoPE, GQA, and SwiGLU, natively designed for DINO latent space.
- **🌐 Multi-Resolution**: Supports training and inference at 512×512, 768×768, 1024×1024, and arbitrary resolutions.
- **🀄 Bilingual**: Native Chinese and English caption support powered by Qwen3-4B text encoder.
- **📊 Scalable Training**: Multi-node distributed training with automatic checkpoint resume, gradient accumulation, and mixed-precision (bf16).

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    CrownFish Pipeline                       │
│                                                             │
│  Text ──→ [Qwen3-4B] ──→ Text Features ──┐                 │
│                                           ├──→ [NextDiT 4B] │
│  Noise ──→ z_noise ──────────────────────┘     │            │
│                                                ↓            │
│                                           z_fused (768-dim) │
│                                                ↓            │
│            [RAE Decoder] ──→ Image (512~1024px)             │
│                                                             │
│  Training Target:                                           │
│  Image ──→ [DINOv3 ViT-B] ──→ {shallow, final} features    │
│                                       ↓                     │
│            [Multi-Scale Fusion] ──→ z_fused (ground truth)  │
└─────────────────────────────────────────────────────────────┘
```

The **Representation Autoencoder (RAE)** replaces the traditional VAE:
- **Encoder**: Frozen DINOv3 ViT-B/16 extracts multi-scale features from blocks [2, 5, 8, 11].
- **Fusion**: Shallow features are projected, concatenated, and transformed into a residual correction (zero-initialized at training start).
- **z_fused** = final-block features + shallow correction → 768-dim per patch token.
- **Decoder**: SD-style convolutional decoder (fully convolutional, supports arbitrary resolution).

## 🗂️ Project Structure

```
CrownFish/
├── rae/                        # Representation Autoencoder (Stage 1)
│   ├── configs/                # RAE training configs
│   ├── dinov3/                 # DINOv3 encoder (frozen backbone)
│   ├── ldm/                    # Decoder modules & losses
│   ├── utils/                  # Data loading & training utilities
│   ├── main_multires.py        # RAE training entry point
│   └── run_train.sh            # RAE training launch script
│
├── t2i/                        # Text-to-Image DiT (Stage 2)
│   ├── configs/                # T2I training configs
│   ├── models/                 # NextDiT 4B model definition
│   ├── transport/              # Flow matching & DPM solver
│   ├── data/                   # WebDataset data loaders
│   ├── eval/                   # Evaluation pipeline & prompts
│   ├── ldm/                    # Autoencoder for decoding
│   ├── dinov3/                 # DINOv3 for encoding
│   ├── util/                   # Misc utilities
│   ├── train_t2i.py            # T2I training entry point
│   ├── sample_t2i.py           # Single-GPU sampling
│   ├── compute_fused_stats.py  # Compute latent normalization stats
│   ├── run_train.sh            # T2I training launch script
│   └── run_eval.sh             # T2I evaluation launch script
│
├── requirements.txt
├── LICENSE
└── README.md
```

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/KlingTeam/CrownFish.git
cd CrownFish
pip install -r requirements.txt

# (Optional) Install Flash Attention for faster training
pip install flash-attn --no-build-isolation
```

### 2. Download Pre-trained Models

Download from [🤗 HuggingFace](https://huggingface.co/KlingTeam/CrownFish):

```bash
mkdir -p t2i/pre-trained

# Download the following files into t2i/pre-trained/:
#   dinov3_vitb16.pth                              — DINOv3 ViT-B/16 encoder weights
#   rae_multiscale_conv_decoder.ckpt               — RAE decoder checkpoint
#   dinov3_vitb16_layer_patchtoken_stats_dist.pt   — Latent normalization statistics
#   Qwen3-4B-Instruct/                            — Text encoder (from HuggingFace)
```

### 3. Inference (Text-to-Image)

```bash
cd t2i

python sample_t2i.py \
    --config configs/config_fused.yaml \
    --ckpt <path_to_dit_checkpoint> \
    --ema \
    --caption_path eval/prompts/eval_300_zh_en.jsonl \
    --resolution "512:512x512" \
    --solver dpm \
    --num_sampling_steps 50 \
    --cfg_scale 4.5 \
    --seed 42 \
    --image_save_path outputs/
```

### 4. Multi-GPU Evaluation

```bash
cd t2i

# Evaluate with latest checkpoint (auto-detect, 8 GPUs)
bash run_eval.sh latest

# Evaluate a specific checkpoint
bash run_eval.sh results/<exp>/checkpoints/0010000

# Use non-EMA weights
bash run_eval.sh latest --no-ema
```

You can override evaluation defaults via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `EVAL_STEPS` | 50 | Number of sampling steps |
| `EVAL_CFG` | 4.5 | Classifier-free guidance scale |
| `EVAL_TIME_SHIFT` | 6.0 | Time shift factor |
| `EVAL_SOLVER` | dpm | ODE solver (`dpm` / `euler` / `midpoint` / `heun`) |

---

## 🏋️ Training

CrownFish training consists of three stages:

### Stage 1 — Train the RAE (Representation Autoencoder)

```bash
cd rae

# 1. Prepare data: organize images into WebDataset .tar shards
# 2. Edit configs/dinov3_multiscale_conv_dec_multires.yaml
#    — Set data_paths to your image dataset directories
#    — Set val_image_dir to your validation image directory

# Single node, 8 GPUs
bash run_train.sh

# Multi-node (e.g. 3 nodes × 8 GPUs)
NNODES=3 NODE_RANK=0 MASTER_ADDR=<ip> bash run_train.sh
NNODES=3 NODE_RANK=1 MASTER_ADDR=<ip> bash run_train.sh
NNODES=3 NODE_RANK=2 MASTER_ADDR=<ip> bash run_train.sh

# Resume from last checkpoint
bash run_train.sh --resume
```

### Stage 2 — Compute Latent Normalization Statistics

After the RAE is trained, compute the per-channel mean and std of fused latent representations on a representative subset of your data:

```bash
cd t2i

python compute_fused_stats.py \
    --autoencoder_config configs/config_fused.yaml \
    --image_dir /path/to/representative/images \
    --output_path pre-trained/dinov3_vitb16_layer_patchtoken_stats_dist.pt \
    --resolution 512 \
    --batch_size 16
```

### Stage 3 — Train the DiT (Text-to-Image)

```bash
cd t2i

# 1. Edit configs/config_fused.yaml:
#    — data.datasets[*].path     → your WebDataset directories
#    — text_encoder.path         → your Qwen3-4B-Instruct path
#    — autoencoder.params.ckpt_path → your trained RAE checkpoint
#    — latent_stats.path         → computed statistics from Stage 2

# Single node, 8 GPUs
bash run_train.sh

# Multi-node (e.g. 24 nodes)
NNODES=24 NODE_RANK=0 MASTER_ADDR=<master_ip> bash run_train.sh

# Resume
bash run_train.sh --resume

# CLI overrides
bash run_train.sh --lr 5e-5 --resol "512,768,1024" --micro_bsz "32,16,6"
```

#### Multi-Resolution Training Strategy

We recommend a two-phase schedule. Edit `t2i/configs/config_fused.yaml`:

```yaml
# Phase 1: 512-only (first ~10K steps — stabilize training)
resol: "512"
micro_bsz: "40"

# Phase 2: Multi-resolution (switch after Phase 1)
# resol: "512,768,1024"
# micro_bsz: "32,16,6"
```

---

## 📦 Data Preparation

CrownFish uses [WebDataset](https://github.com/webdataset/webdataset) tar format for efficient, streaming, large-scale training. This is the same data format adopted by projects such as [BLIP3-o](https://github.com/JiuhaiChen/BLIP3o).

### Creating WebDataset Shards

You can use tools like [img2dataset](https://github.com/rom1504/img2dataset) or write a simple script to pack your images and captions into `.tar` shards. Each shard is a standard tar archive containing a set of related files per sample, grouped by a shared key prefix.

### T2I Training Data Format

Each sample in a tar shard should contain an image and its associated captions:

```
sample_000001.jpg               # RGB image
sample_000001.txt_en_short      # English short caption
sample_000001.txt_en_mid        # English medium caption
sample_000001.txt_en_long       # English long caption
sample_000001.txt_zh_short      # Chinese short caption (optional)
sample_000001.txt_zh_mid        # Chinese medium caption (optional)
sample_000001.txt_zh_long       # Chinese long caption (optional)
```

During training, for each sample a caption is randomly selected:
- **Language**: 50% English / 50% Chinese
- **Length**: 10% short / 35% mid / 55% long (configurable in the YAML config)

> 💡 **Tip**: If you only have English captions, the model will still train correctly — the Chinese caption keys are optional and will be skipped gracefully.

### RAE Training Data Format

For the RAE (Stage 1), only images are needed — no captions required:

```
sample_000001.jpg    # RGB image (any resolution with min side ≥ 384px)
```

### Example: Packing a Dataset

```python
import tarfile, io

with tarfile.open("shard_000000.tar", "w") as tar:
    for idx, (img_path, captions) in enumerate(your_dataset):
        key = f"{idx:09d}"

        # Add image
        img_bytes = open(img_path, "rb").read()
        info = tarfile.TarInfo(name=f"{key}.jpg")
        info.size = len(img_bytes)
        tar.addfile(info, io.BytesIO(img_bytes))

        # Add captions (e.g. {"txt_en_short": "...", "txt_en_mid": "...", ...})
        for suffix, text in captions.items():
            text_bytes = text.encode("utf-8")
            info = tarfile.TarInfo(name=f"{key}.{suffix}")
            info.size = len(text_bytes)
            tar.addfile(info, io.BytesIO(text_bytes))
```

---

## 📊 Model Configurations

### NextDiT 4B (Text-to-Image Backbone)

| Component | Configuration |
|-----------|---------------|
| Total Parameters | 4.0B |
| Hidden Dim | 2880 |
| Layers | 32 |
| Attention Heads | 24 (GQA with 8 KV heads) |
| Head Dim | 120 (3D RoPE: 40+40+40) |
| Patch Size | 1 |
| Input Channels | 768 (DINOv3 ViT-B output) |

### RAE (Representation Autoencoder)

| Component | Configuration |
|-----------|---------------|
| Encoder | DINOv3 ViT-B/16 (frozen, 86M params) |
| Shallow Fusion Blocks | [2, 5, 8] |
| Fusion Dim | 256 |
| Decoder | SD-style conv (ch=128, ch_mult=[1,1,2,2,4]) |
| Latent Dim | 768 per token |
| Spatial Downsampling | 16× (patch size 16) |

---


---

## 🔧 Tips & FAQ

| Item | Note |
|------|------|
| **Loss spike on resume** | Normal — optimizer states re-initialized. Recovers within 200–500 steps. |
| **Changing GPU/node count** | Safe to resume with different GPU or node counts. |
| **Blurry at ~2K steps** | Expected — contours ~5K steps, clarity ~10K steps. |
| **Data sampling** | Equal-weight sampling across datasets (not proportional to size). |
| **Eval VRAM** | All models loaded ≈ 17 GB. Requires GPU with ≥ 24 GB. |
| **Flash Attention** | Optional but recommended — ~30% training speedup. |

---

## 🙏 Acknowledgments

We gratefully acknowledge the following projects:

- **[SVG](https://github.com/shiml20/SVG)** — VAE-free latent diffusion with DINO representations
- **[Lumina-Image-2.0](https://github.com/Alpha-VLLM/Lumina-T2X)** — DiT architecture and distributed training
- **[DINOv3](https://github.com/facebookresearch/dinov3)** — Visual encoder backbone
- **[Qwen3](https://github.com/QwenLM/Qwen3)** — Bilingual text encoder
- **[WebDataset](https://github.com/webdataset/webdataset)** — Scalable streaming data loading

---

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
