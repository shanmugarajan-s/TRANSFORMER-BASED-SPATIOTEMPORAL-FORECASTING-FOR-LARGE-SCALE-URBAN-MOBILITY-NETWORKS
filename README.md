# Spatiotemporal Urban Mobility Transformer

A PyTorch spatiotemporal traffic forecasting framework evaluated on **Caltrans PeMS08**, combining factorized temporal self-attention, kernelized spatial attention (`LinearSpatialAttention`), learnable adaptive graph affinity, and multi-horizon physical road graph diffusion.

All benchmark metrics, 3-seed freshly retrained checkpoint evaluations, and empirical hardware scaling figures are grounded in [`results.json`](./results.json) and [`scalability_empirical.json`](./scalability_empirical.json).

---

## 1. Architectural Overview & Complexity Analysis

### Components (`models/st_transformer.py`, `models/layers.py`)
1. **Temporal Self-Attention**: Standard attention along the $P = 12$ time steps ($\mathcal{O}(P^2)$ over 1-hour windows).
2. **Kernelized Spatial Attention (`LinearSpatialAttention`)**: Computes $\phi(Q)(\phi(K)^\top V)$ with $\phi(x) = \text{ELU}(x) + 1.0$ inside the attention sub-block, avoiding an $N \times N$ attention score matrix within that single term.
3. **Dense Graph Bias & Horizon Diffusion Shortcuts (Current Bottleneck)**:
   - `compute_spatial_bias()` constructs dense $N \times N$ adaptive affinity ($E_{\text{src}} E_{\text{dst}}^\top$) fused with `static_adj` ($N \times N$).
   - `PropagationDelayModeling` materializes dense $(H, N, N)$ attenuation tensors ($H = 12$ horizons) and diffuses via `torch.einsum('hmn, bhnd -> bhmd', ...)`.
   - **Important Scalability Reality**: Because the full hybrid model constructs dense $(N, N)$ and $(H, N, N)$ tensors, end-to-end GPU memory and latency scale **super-linearly** (trending $\mathcal{O}(N^2)$ at large $N$), NOT linearly $\mathcal{O}(N)$ overall. Migrating shortcuts to sparse COO/CSR operators is required before scaling to $N \ge 10{,}000$.
4. **Discrete Periodic Embeddings**: 288 daily 5-minute slots ($t_{\text{slot}} \in [0, 287]$) and 7 day-of-week embeddings ($t_{\text{dow}} \in [0, 6]$), injected for both `x_time` (input) and `y_time` (future horizon context).

---

## 2. Empirical Hardware Scalability (`benchmark_real_scalability.py`)

Measured directly on CUDA (`batch_size=4`, `seq_len=12`, `pred_len=12`, from [`scalability_empirical.json`](./scalability_empirical.json)):

| Nodes ($N$) | Avg Latency (ms) | Peak GPU Memory (MB) | Parameters | Scaling Observation |
| :---: | :---: | :---: | :---: | :--- |
| **10** | 6.99 ± 0.91 ms | 11.27 MB | 164,063 | Small graph baseline |
| **50** | 6.64 ± 0.86 ms | 16.03 MB | 167,903 | Launch overhead dominated |
| **100** | 21.57 ± 16.95 ms | 22.18 MB | 172,703 | Dense tensors remain small |
| **170** *(PeMS08)* | 19.60 ± 6.59 ms | 31.14 MB | 179,423 | Target PeMS08 graph scale |
| **300** | 57.22 ± 3.83 ms | 48.46 MB | 191,903 | Latency rises ~2.9× over 170 |
| **500** | 80.21 ± 12.88 ms | 77.44 MB | 211,103 | Dense $N \times N$ growth begins dominating |
| **1,000** | **222.04 ± 94.68 ms** | **202.96 MB** | 259,103 | **2.62× memory** & **2.77× latency** vs $N=500$ |

---

## 3. Benchmarks on Caltrans PeMS08 (3-Seed Retrained Current Codebase)

### Exact Dataset Split & Window Counts
- **Dataset**: Caltrans PeMS08 ($N=170$ loop detectors, $17{,}856$ 5-minute timesteps over July–Aug 2016, Traffic Flow in vehicles/5-min)
- **Chronological Split**: **60% Train** (`10,713` timesteps / `10,690` sliding windows) | **20% Val** (`3,571` timesteps / `3,548` windows) | **20% Test** (**`3,572` timesteps** / **`3,549` sliding windows**)
- **Training Configuration**: 25 epochs, AdamW (`lr=1e-3`, `wd=1e-4`), CosineAnnealingLR (`eta_min=1e-5`), `batch_size=32`, CUDA AMP FP16 forward with FP32 `masked_mae + 0.3 * symmetric_masked_diff_mae`, `716`-edge bidirectional Gaussian `static_adj` (`546` off-diagonal edges + `170` self-loops), and `uses_y_time=True`. Final test evaluation runs in full FP32.

### 3-Seed Fresh Retrain Results (`checkpoints/suite/` & `checkpoints/best_st_transformer.pt`)

| Run / Seed | Best Ep | Val MAE | 5m MAE | 15m MAE | 30m MAE | 60m MAE | Avg MAE | Avg RMSE | Avg MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Seed 42** *(Promoted to `best_st_transformer.pt`)* | 25 | 16.13 | 14.08 | 14.70 | 15.48 | 17.45 | 15.63 | 24.69 | 10.21% |
| **Seed 43** | 25 | 16.15 | 14.29 | 14.72 | 15.54 | 17.25 | 15.67 | 24.66 | 10.33% |
| **Seed 44** | 23 | 15.91 | 13.92 | 14.55 | 15.33 | 17.01 | 15.44 | 24.50 | 9.84% |
| **3-Seed Mean ± Std** | — | **16.06 ± 0.11** | **14.10 ± 0.15** | **14.66 ± 0.08** | **15.45 ± 0.09** | **17.24 ± 0.18** | **15.58 ± 0.10** | **24.62 ± 0.08** | **10.13 ± 0.21%** |

### Measured Baselines vs 3-Seed Retrained Model (`3,549` Test Windows)

| Model | 15m MAE | 30m MAE | 60m MAE | Avg MAE | Avg RMSE | Avg MAPE | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Historical Average (HA)** | 36.47 | 36.47 | 36.45 | 36.46 | 54.20 | 23.64% | Empirical (`baselines.py`) |
| **Persistence (Last Step)** | 19.57 | 24.27 | 34.73 | 25.30 | 38.66 | 15.15% | Empirical (`baselines.py`) |
| **ST-Transformer (3-Seed Mean ± Std)** | **14.66 ± 0.08** | **15.45 ± 0.09** | **17.24 ± 0.18** | **15.58 ± 0.10** | **24.62 ± 0.08** | **10.13 ± 0.21%** | **Empirical (`evaluate.py`)** |

### Verified Literature Benchmarks (PeMS08 6:2:2 Split, 12-Step Horizon Average)

| Model | Avg MAE | Avg RMSE | Avg MAPE | Paper & Verified Benchmark Source |
| :--- | :---: | :---: | :---: | :--- |
| **FC-LSTM** | 22.20 | 34.06 | 14.20% | Sutskever et al., NeurIPS 2014 *(PeMS08 6:2:2 per Song et al., AAAI 2020 & Li & Zhu, AAAI 2021)* |
| **Graph WaveNet** | 19.13 | 31.05 | 12.68% | Wu et al., IJCAI 2019 *(default PeMS08 reprod. in Li & Zhu, AAAI 2021 STFGNN; tuned BasicTS ~15.0–15.7 MAE)* |
| **ASTGCN(r)** | 18.61 | 28.16 | 13.08% | Guo et al., AAAI 2019 *(PeMS08 6:2:2 per Song et al., AAAI 2020 & Li & Zhu, AAAI 2021)* |
| **STGCN** | 18.02 | 27.83 | 11.40% | Yu et al., IJCAI 2018 *(PeMS08 6:2:2 per Song et al., AAAI 2020 & Li & Zhu, AAAI 2021)* |
| **DCRNN** | 17.86 | 27.83 | 11.45% | Li et al., ICLR 2018 *(PeMS08 6:2:2 per Song et al., AAAI 2020 & Li & Zhu, AAAI 2021)* |
| **STSGCN** | 17.13 | 26.80 | 10.96% | Song et al., AAAI 2020 *(PeMS08 6:2:2, 12-step average)* |
| **AGCRN** | **15.95** | **25.22** | **10.09%** | Bai et al., NeurIPS 2020 *(PeMS08 6:2:2, 12-step average)* |

> **Honest Assessment & Pending Ablations**:
> - Across 3 freshly trained seeds on the current fixed codebase, our model achieves **`15.58 ± 0.10` MAE** (`+38.4%` MAE reduction vs Persistence `25.30`), tracking slightly below `AGCRN (15.95)` within minor literature setup/framework tolerance (`~0.37` MAE difference vs a single-reported paper figure).
> - **Pending Component Ablations**: 3-seed ablation runs (`--attention_type linear`, `--no_delay_modeling`, `--no_adaptive_adj`, `--no_spatial_prior` — 12 runs ≈ 2.5–3 hours on RTX 3050) have **not yet been executed** on the retrained codebase. Accordingly, no causal claim is made yet regarding individual contribution of physical shockwave delay or graph diffusion shortcuts.
> - **Unmodified Scope Items**: Global `StandardScaler`, direct normalized forecast targets (without last-value residual), and independent split slicing (`Train 10,690 / Val 3,548 / Test 3,549`) were kept unchanged.

---

## 4. Data Scope & Test-Split Replay Server
- All evaluation and dashboard telemetry operate strictly on held-out **Caltrans PeMS08 test-split replay** (`serve_dashboard.py` `/api/snapshot` & `/api/predict`, NOT live real-time field sensor streams). External commercial traffic APIs and `.env` credentials were permanently removed. An earlier exploratory live polling prototype (~120 rows, 10 junctions, ~20 hours) was discarded because ~20 hours is insufficient for deep forecasting (1–4+ weeks required).
- Detector coordinates in `data_cache/pems08_geo.json` are visual corridor projections along I-10 / I-15 / I-215 for map rendering rather than physical Caltrans survey monuments.

---

## 5. Run Instructions
```powershell
# Verify backend modules, 3-seed results, & predictions
python verify_all_modules.py

# Evaluate promoted Seed-42 checkpoint on all 3,549 PeMS08 test windows
python evaluate.py --checkpoint checkpoints/best_st_transformer.pt --dataset pems08

# Evaluate classical test baselines (HA & Persistence) on exact 3,549 windows
python experiments/baselines.py

# Start local PeMS08 test-split replay server & dashboard (http://127.0.0.1:8000/index.html)
python serve_dashboard.py --port 8000

# Evaluate trained checkpoint in eval_only mode
python train.py --eval_only --checkpoint checkpoints/best_st_transformer.pt

# Train ST-Transformer on PeMS08 (NVIDIA GPU with CUDA AMP FP16)
python train.py --dataset pems08 --epochs 25 --seed 42
```
