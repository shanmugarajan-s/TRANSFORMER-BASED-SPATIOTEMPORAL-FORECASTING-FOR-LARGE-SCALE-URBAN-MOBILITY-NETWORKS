# Transformer-Based Spatiotemporal Traffic Forecasting (Caltrans PeMS08)
## Technical Architecture, 3-Seed Retrain Evaluation & Limitations Report

---

### 1. Executive Summary

This project implements a PyTorch **Spatio-Temporal Transformer (`STTransformer`)** for multi-horizon freeway traffic flow forecasting (12 steps / 1-hour lookback $\rightarrow$ 12 steps / 1-hour future) evaluated strictly on the held-out **Caltrans PeMS08** dataset ($N = 170$ loop detectors, $17{,}856$ 5-minute intervals over July–August 2016).

Key engineering characteristics:
1. **Factorized Spatiotemporal Blocks**: Decouples temporal self-attention ($P=12$) from kernelized spatial attention (`LinearSpatialAttention`) combined with physical road-graph diffusion and horizon wave attenuation.
2. **3-Seed Verified Current-Codebase Retrain**: All model weights in `checkpoints/suite/` and `checkpoints/best_st_transformer.pt` were freshly retrained from scratch (`25 epochs`, `716`-edge bidirectional Gaussian `static_adj`, `diff_weight=0.3`, `uses_y_time=True`) across seeds `42, 43, 44`, achieving **`15.58 ± 0.10 MAE | 24.62 ± 0.08 RMSE | 10.13 ± 0.21% MAPE`** on the `3,549`-window test split.
3. **On-Demand PeMS08 Test-Split Replay Backend (`serve_dashboard.py`) & UI (`index.html`)**: Replays held-out test-split windows across all 170 detectors via `/api/snapshot` and `/api/predict` (strict loopback CORS; HTTP `400`/`503` validation), paired with an interactive 3D Traffic Officer monitor displaying deterministic rule-based regime thresholds (`< 270`, `270–339`, `>= 340 veh/5m`).

---

### 2. Model Architecture & True Scaling Behavior

Implemented across `models/st_transformer.py` and `models/layers.py`:
- **Input & Calendar Embeddings**: $X \in \mathbb{R}^{B \times 12 \times N \times 1}$ projected to $d_{\text{model}} = 64$, summed with time-of-day (288 slots), day-of-week (7 days), and node embeddings; future horizon context `y_time` adds `tod_emb + dow_emb` onto `h_out`.
- **Temporal & Hybrid Spatial Blocks**: Multi-head temporal attention ($h=4$) paired with kernelized $\phi(Q)(\phi(K)^\top V)$ attention (`LinearSpatialAttention`) and a fused dense spatial prior ($0.5 \cdot \text{AdaptiveAdj} + 0.5 \cdot \text{StaticAdj}$).
- **Horizon Delay Diffusion (`PropagationDelayModeling`)**: Materializes $(H, N, N)$ attenuation tensors applied via `torch.einsum('hmn, bhnd -> bhmd', ...)`.

#### Empirical Scaling Measurement (Why It Is NOT End-to-End $\mathcal{O}(N)$)
While the associative $\phi(Q)(\phi(K)^\top V)$ term is $\mathcal{O}(N)$ alone, dense $N \times N$ adjacency matrices (`compute_spatial_bias()`, `static_adj`) and dense $(H, N, N)$ tensors (`PropagationDelayModeling`) cause super-linear scaling on CUDA (`benchmark_real_scalability.py`, `scalability_empirical.json`, `batch_size=4`):

| Nodes ($N$) | Latency (ms) | Peak Memory (MB) | Step-to-Step Observation |
| :---: | :---: | :---: | :--- |
| **10** | 6.99 | 11.27 | Baseline |
| **50** | 6.64 | 16.03 | Small-tensor kernel regime |
| **100** | 21.57 | 22.18 | $2.0\times$ nodes vs 50 $\rightarrow 1.38\times$ mem |
| **170** *(PeMS08)* | 19.60 | 31.14 | Target PeMS08 graph scale |
| **300** | 57.22 | 48.46 | Growing dense overhead |
| **500** | 80.21 | 77.44 | Dense $N \times N$ + $H \times N \times N$ prominent |
| **1,000** | **222.04** | **202.96** | **$500 \to 1000$: 2.62× memory, 2.77× latency** |

---

### 3. Exact Split & 3-Seed Retrained Benchmark Results

For $T = 17{,}856$ timesteps (`train_ratio=0.6`, `val_ratio=0.2`):
- **Train**: `0..10712` (`10,713` timesteps $\rightarrow$ `10,690` sliding windows; global scaler $\mu=229.66, \sigma=145.64$)
- **Validation**: `10713..14283` (`3,571` timesteps $\rightarrow$ `3,548` sliding windows)
- **Test**: **`14284..17855` (`3,572` timesteps $\rightarrow$ `3,549` sliding windows)**

#### 3-Seed Training Summary (Current Codebase, 25 Epochs, `RTX 3050` CUDA AMP FP16 + FP32 Eval)
- **Seed 42** (Best Ep 25, MD5 `7042ddb1a7d8...`): Val `16.13` $\rightarrow$ Test **`15.63 MAE | 24.69 RMSE | 10.21% MAPE`** (`5m=14.08`, `15m=14.70`, `30m=15.48`, `60m=17.45`)
- **Seed 43** (Best Ep 25, MD5 `d8d1eaca1bba...`): Val `16.15` $\rightarrow$ Test **`15.67 MAE | 24.66 RMSE | 10.33% MAPE`** (`5m=14.29`, `15m=14.72`, `30m=15.54`, `60m=17.25`)
- **Seed 44** (Best Ep 23, MD5 `7bb514bf85e4...`): Val `15.91` $\rightarrow$ Test **`15.44 MAE | 24.50 RMSE | 9.84% MAPE`** (`5m=13.92`, `15m=14.55`, `30m=15.33`, `60m=17.01`)
- **Aggregate Mean ± Std**: **`15.58 ± 0.10 MAE | 24.62 ± 0.08 RMSE | 10.13 ± 0.21% MAPE`** (`15m: 14.66 ± 0.08`, `30m: 15.45 ± 0.09`, `60m: 17.24 ± 0.18`).

#### Comparison Against Measured & Literature Baselines (PeMS08 6:2:2, 12-Step Avg)

| Model | Source & Protocol | Avg MAE | Avg RMSE | Avg MAPE |
| :--- | :--- | :---: | :---: | :---: |
| **Historical Average (HA)** | Measured (`experiments/baselines.py`, 3,549 windows) | 36.46 | 54.20 | 23.64% |
| **Persistence (Last Step)** | Measured (`experiments/baselines.py`, 3,549 windows) | 25.30 | 38.66 | 15.15% |
| **FC-LSTM** *(Sutskever et al., NeurIPS'14)* | Lit. 12-step avg *(Song'20 / Li & Zhu'21)* | 22.20 | 34.06 | 14.20% |
| **Graph WaveNet** *(Wu et al., IJCAI'19)* | Lit. 12-step avg *(Li & Zhu, AAAI'21; tuned ~15.0)* | 19.13 | 31.05 | 12.68% |
| **ASTGCN(r)** *(Guo et al., AAAI'19)* | Lit. 12-step avg *(Song'20 / Li & Zhu'21)* | 18.61 | 28.16 | 13.08% |
| **STGCN** *(Yu et al., IJCAI'18)* | Lit. 12-step avg *(Song'20 / Li & Zhu'21)* | 18.02 | 27.83 | 11.40% |
| **DCRNN** *(Li et al., ICLR'18)* | Lit. 12-step avg *(Song'20 / Li & Zhu'21)* | 17.86 | 27.83 | 11.45% |
| **STSGCN** *(Song et al., AAAI'20)* | Lit. 12-step avg *(Song et al., AAAI'20)* | 17.13 | 26.80 | 10.96% |
| **AGCRN** *(Bai et al., NeurIPS'20)* | Lit. 12-step avg *(Bai et al., NeurIPS'20)* | 15.95 | 25.22 | 10.09% |
| **ST-Transformer (3-Seed Mean ± Std)** | **Measured (`evaluate.py`, current codebase)** | **15.58 ± 0.10** | **24.62 ± 0.08** | **10.13 ± 0.21%** |

---

### 4. Known Gaps, Pending Ablations & Data Limitations
1. **Pending 3-Seed Component Ablations**: Systematic 3-seed ablations (`--attention_type linear`, `--no_delay_modeling`, `--no_adaptive_adj`, `--no_spatial_prior` — 12 runs ≈ 2.5–3 hours) have **not yet been executed** on the retrained codebase. Therefore, individual causal attribution claims (e.g., whether `PropagationDelayModeling` or `static_adj` improves MAE over pure linear attention) remain unverified until that ablation sweep runs.
2. **Unmodified Architecture Scope**: Global scalar `StandardScaler`, direct normalized predictions (vs last-value residual), and independent split boundary slicing (`Train 10,690 / Val 3,548 / Test 3,549`) were kept unchanged.
3. **Test-Split Replay vs Live Telemetry**: The dashboard replays historical Caltrans PeMS08 test-split windows (July–August 2016) rather than real-time sensor streams. Prior exploratory commercial API polling code (~120 rows across 10 junctions) and `.env` credentials were permanently removed.
4. **Coordinate Projections**: Coordinates in `data_cache/pems08_geo.json` are visual corridor projections along I-10 / I-15 / I-215 for map rendering, not official Caltrans survey monuments.
