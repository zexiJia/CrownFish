
---

## 🔧 Tips & FAQ

| Item | Note |
|-------|------|
| **Loss spike on resume** | Normal — optimizer states are re-initialized. Loss recovers within 200–500 steps. |
| **Changing GPU/node count** | Safe to resume with a different number of GPUs or nodes. |
| **Blurry images at ~2K steps** | Expected — contours emerge around ~5K steps, details sharpen by ~10K steps. |
| **Data sampling** | Datasets are sampled with equal weight by default (not proportional to dataset size). |
| **Eval VRAM** | All models loaded ≈ 17 GB. Requires a GPU with ≥ 24 GB memory. |
| **Flash Attention** | Optional but recommended — provides ~30% training speedup. |

---

## 🙏 Acknowledgments

We gratefully acknowledge the following projects:

- **[SVG](https://github.com/shiml20/SVG)** — Core idea of VAE-free latent diffusion with DINO representations
- **[Lumina-Image-2.0](https://github.com/Alpha-VLLM/Lumina-T2X)** — DiT architecture and distributed training infrastructure
- **[DINOv3](https://github.com/facebookresearch/dinov3)** — Visual foundation model encoder backbone
- **[Qwen3](https://github.com/QwenLM/Qwen3)** — Bilingual text encoder
- **[WebDataset](https://github.com/webdataset/webdataset)** — Scalable streaming data loading

---

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
