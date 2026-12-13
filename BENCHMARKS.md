# ChordFormer vs. Bidirectional Mambaformer — Benchmarks & Evaluation Logs

Reproducible evaluation and sequence-scaling benchmarks comparing the **ChordFormer** (Conformer with quadratic $O(L^2)$ Transformer-XL relative self-attention) baseline against the linear-time **Bidirectional Mamba SSM** (`Mambaformer`, `Minimal Mambaformer`, and `Hybrid Mamba+SWA`) architectures across branches of this repository.

---

## Experimental Setup

- **Corpus:** Humphrey & Bello consolidated chord recognition dataset — **1,217** paired audio + Harte `.lab` files (60% train / 20% val / 20% test split).
- **Test Split:** **2,390** non-overlapping 23.2s segments (**2,260,292** valid frames at `sr=22050`, `hop_length=512`, `252` CQT bins / 36 bins per octave).
- **Decoding:** Identical Viterbi CRF post-processing (`penalty=2.0`) across all 6 factorized chord heads (`Root/Triad`, `Bass`, `7th`, `9th`, `11th`, `13th`).
- **Metrics:** Standard `mir_eval.chord` duration-weighted **WCSR** (`root`, `thirds`, `majmin`, `triads`, `sevenths`, `tetrads`, `mirex`) plus per-head frame-wise accuracy (`acc_frame`) and class-wise macro recall (`acc_class`).
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6,140 MiB VRAM), PyTorch `2.11.0+cu130`, `bfloat16` autocast, `mamba-ssm`.

---

## 1. Test-Set Accuracy (`mir_eval` WCSR & Per-Head Metrics)

All committed checkpoints evaluated on the exact same 2,390-segment (23.2s) test split:

| Model | Branch / Commit | Train Clip | Trainable Params | Ckpt Size | Root | Thirds | MajMin | Triads | Sevenths | Tetrads | MIREX | Root/Triad Frame Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ChordFormer (10s)** | [`a196929`](https://github.com/shojha24/chord-gen-test/commit/a196929) | 10.0s | 6,446,448 | 44.19 MiB | 80.71% | 77.06% | 75.72% | 72.65% | 62.66% | 59.62% | 77.91% | 73.32% |
| **ChordFormer (23.2s)** | [`chordformer`](https://github.com/shojha24/chord-gen-test/tree/chordformer) (`5-11`) | 23.2s | 6,446,448 | 44.19 MiB | **83.89%** | **80.70%** | 79.08% | 76.05% | **65.88%** | **62.81%** | **81.09%** | 76.71% |
| **BiMamba Conformer** | [`mambaformer`](https://github.com/shojha24/chord-gen-test/tree/mambaformer) (`6a9b05c`) | 10.0s | 9,160,048 | 35.03 MiB | 83.72% | 80.12% | 78.58% | 75.57% | 65.49% | 62.51% | 79.83% | 76.12% |
| **Minimal Mambaformer** | [`cbd2f8a`](https://github.com/shojha24/chord-gen-test/commit/cbd2f8a) | 10.0s | **6,229,360** | **23.81 MiB** | 83.49% | 80.14% | 77.29% | 74.41% | 63.46% | 60.64% | 78.84% | 74.96% |
| **Minimal Mamba + PitchAware** | [`e3c7117`](https://github.com/shojha24/chord-gen-test/commit/e3c7117) / [`mir_eval`](https://github.com/shojha24/chord-gen-test/tree/mir_eval) | 10.0s | 6,423,044 | 24.55 MiB | 83.57% | 80.13% | 78.27% | 75.26% | 64.64% | 61.63% | 79.66% | 75.78% |
| **Mambaformer (Transient + DS-Gate)** | [`2acf604`](https://github.com/shojha24/chord-gen-test/commit/2acf604) | 23.2s | 7,220,228 | 27.60 MiB | 83.38% | 79.87% | **79.50%** | 76.19% | 65.34% | 62.04% | 80.63% | 76.67% |
| **Hybrid Mamba + SWA (`expand=1`)** | [`minimal-mamba`](https://github.com/shojha24/chord-gen-test/tree/minimal-mamba) (`5-13`) | 23.2s | 8,207,620 | 31.40 MiB | 83.76% | 80.60% | 79.47% | **76.42%** | 65.24% | 62.18% | 80.87% | **77.00%** |

### Key Accuracy Findings
- **Zero-shot length generalization:** Even when trained only on **10.0s** clips, `BiMamba Conformer` (`83.72%` Root / `78.58%` MajMin) and `Minimal Mamba + PitchAware` (`83.57%` Root / `78.27%` MajMin) generalize cleanly to **23.2s** evaluation clips, outperforming the 10.0s `ChordFormer` (`80.71%` Root / `75.72%` MajMin) by **+2.9% to +3.0% WCSR**.
- **Parity / gains vs. 23.2s ChordFormer:** `Mambaformer (Transient + DS-Gate)` and `Hybrid Mamba + SWA` match or exceed the 23.2s `ChordFormer` baseline on **MajMin** (`79.50%` vs `79.08%`), **Triads** (`76.42%` vs `76.05%`), and **Root/Triad Frame Accuracy** (`77.00%` vs `76.71%`).

### Per-Head Frame & Class-Wise Accuracy (Selected Models)

| Head | ChordFormer 23.2s (Frame / Class) | Minimal Mamba + PitchAware (Frame / Class) | Hybrid Mamba+SWA (Frame / Class) |
|---|---:|---:|---:|
| **Root/Triad** (85 classes) | 76.71% / 49.10% | 75.78% / 47.45% | **77.00%** / 46.62% |
| **Bass** (13 classes) | 85.81% / 84.64% | 85.91% / 84.52% | **85.96%** / **84.66%** |
| **7th** (4 classes) | 79.16% / **71.19%** | **79.35%** / 69.88% | 79.00% / 69.66% |
| **9th** (4 classes) | 89.50% / **42.08%** | 90.01% / 39.07% | **90.28%** / 36.62% |
| **11th** (3 classes) | **98.16%** / **49.61%** | 97.96% / 48.05% | 98.02% / 47.60% |
| **13th** (3 classes) | 96.22% / 45.69% | 96.20% / 44.39% | **96.55%** / **47.73%** |

---

## 2. Parameter & Checkpoint Footprint Breakdown

| Model | Trainable Parameters | Non-Trainable Buffers (`state_dict`) | Checkpoint Size (`.pt`) | vs. ChordFormer Ckpt |
|---|---:|---:|---:|---:|
| **ChordFormer** (`chordformer`) | 6,446,448 | 5,122,052 (`4 × 5000×256` `pos_emb_buffer` + BN) | 44.19 MiB (46.33 MB) | baseline |
| **BiMamba Conformer** (`mambaformer`) | 9,160,048 | 2,052 (BN) | 35.03 MiB (36.73 MB) | -20.7% |
| **Minimal Mambaformer** (`cbd2f8a`) | **6,229,360** (-3.4% vs CF; **-32.0%** vs BiMamba) | 0 | **23.81 MiB** (24.97 MB) | **-46.1%** |
| **Minimal Mamba + PitchAware** (`e3c7117`) | 6,423,044 (-0.4% vs CF; -29.9% vs BiMamba) | 0 | 24.55 MiB (25.75 MB) | **-44.4%** |
| **Mambaformer Transient+DS** (`2acf604`) | 7,220,228 | 0 | 27.60 MiB (28.94 MB) | -37.5% |
| **Hybrid Mamba+SWA (`expand=1`)** (`minimal-mamba`) | 8,207,620 | 2,052 | 31.40 MiB (32.92 MB) | -29.0% |

---

## 3. Sequence-Length Scaling: Latency & Peak VRAM ($O(L)$ vs. $O(L^2)$)

Measured on RTX 4050 (6,140 MiB VRAM cap enforced at 95% to prevent WSL2/WDDM host-RAM paging), `bfloat16` autocast, 2 warmup + 5 timed iterations (median latency):

### Inference (`batch_size=1`)

| Clip Length (Frames) | ChordFormer | BiMamba Conformer | Minimal Mambaformer (`cbd2f8a`) | Minimal Mamba + PitchAware (`e3c7117`) | Hybrid Mamba+SWA (`expand=1`) |
|---|---:|---:|---:|---:|---:|
| **10.0s** (`430`) | 11.96 ms / 80.2 MB | 24.64 ms / 70.6 MB | **10.10 ms / 53.8 MB** | **9.52 ms / 54.9 MB** | 28.72 ms / 76.6 MB |
| **23.2s** (`1,000`) | 8.31 ms / 172.6 MB | 12.64 ms / 112.0 MB | **8.13 ms / 83.5 MB** | 13.96 ms / 85.3 MB | 21.67 ms / 154.6 MB |
| **60.0s** (`2,584`) | 40.07 ms / 572.5 MB | 12.71 ms / 131.1 MB | **8.41 ms / 102.3 MB** | **8.30 ms / 104.2 MB** | 21.76 ms / 441.8 MB |
| **116.1s** (`5,000`) | 138.03 ms / 1,822.8 MB | 16.71 ms / 158.5 MB | **12.90 ms / 125.6 MB** | **13.12 ms / 127.5 MB** | 45.25 ms / 1,331.4 MB |
| **180.0s** (`7,752`) | *Fails (`max_len=5000`)* | 24.38 ms / 190.7 MB | **16.09 ms / 155.6 MB** | **16.45 ms / 157.5 MB** | 92.25 ms / 2,979.9 MB |
| **240.0s** (`10,336`) | *Fails (`max_len=5000`)* | 31.42 ms / 218.4 MB | **23.82 ms / 180.8 MB** | **24.95 ms / 182.6 MB** | *OOM* |

### Training Step — Forward + Backward (`batch_size=4`)

| Clip Length (Frames) | ChordFormer | BiMamba Conformer | Minimal Mambaformer (`cbd2f8a`) | Minimal Mamba + PitchAware (`e3c7117`) | Hybrid Mamba+SWA (`expand=1`) |
|---|---:|---:|---:|---:|---:|
| **10.0s** (`430`) | 32.68 ms / 352.0 MB | 33.94 ms / 279.7 MB | **32.39 ms / 185.6 MB** | 36.53 ms / 193.2 MB | 56.48 ms / 298.9 MB |
| **23.2s** (`1,000`) | 82.16 ms / 1,088.2 MB | 47.47 ms / 559.8 MB | **31.82 ms / 358.8 MB** | 38.76 ms / 376.4 MB | 66.91 ms / 740.9 MB |
| **60.0s** (`2,584`) | **OOM** (>5.8 GB) | 135.88 ms / 1,308.0 MB | **101.78 ms / 826.3 MB** | 114.31 ms / 867.5 MB | 210.36 ms / 2,785.9 MB |
| **116.1s** (`5,000`) | **OOM** | 244.81 ms / 2,515.2 MB | **180.68 ms / 1,577.4 MB** | 203.43 ms / 1,656.0 MB | **OOM** |
| **180.0s** (`7,752`) | *Fails (`max_len=5000`)* | 364.08 ms / 3,787.5 MB | **267.86 ms / 2,369.8 MB** | 296.84 ms / 2,493.1 MB | **OOM** |
| **240.0s** (`10,336`) | *Fails (`max_len=5000`)* | 500.23 ms / 5,019.3 MB | **363.37 ms / 3,141.9 MB** | 410.42 ms / 3,306.0 MB | **OOM** |

### Key Scaling Takeaways
- At **23.2s training (`bs=4`)**, `Minimal Mambaformer` is **2.58× faster** (`31.8 ms` vs `82.2 ms`) and uses **67% less VRAM** (`358.8 MB` vs `1,088.2 MB`) than `ChordFormer`.
- At **60s training (`bs=4`)**, `ChordFormer` **OOMs** on a 6 GB GPU, while `Minimal Mambaformer` uses only **826.3 MB** — and continues scaling linearly all the way to **4-minute full songs (`10,336` frames)** in **3.14 GB** VRAM.
- At **~2-minute inference (`5,000` frames)**, `Minimal Mambaformer` is **10.7× faster** (`12.9 ms` vs `138.0 ms`) and uses **14.5× less VRAM** (`125.6 MB` vs `1,822.8 MB`) than `ChordFormer`.

---

## Raw Logs

Raw JSON outputs from these runs are stored in [`benchmark_logs/eval_results.json`](benchmark_logs/eval_results.json) and [`benchmark_logs/scaling_results.json`](benchmark_logs/scaling_results.json).
