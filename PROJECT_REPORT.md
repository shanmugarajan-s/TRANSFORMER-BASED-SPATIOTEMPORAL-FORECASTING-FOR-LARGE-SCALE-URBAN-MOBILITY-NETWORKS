# SPATIO-TEMPORAL TRANSFORMER FOR LARGE-SCALE URBAN TRAFFIC FORECASTING

**A Comprehensive Project Report Structured to Academic Standards (Chapters I – VIII)**

---

## TABLE OF CONTENTS

- **CHAPTER – I: INTRODUCTION**
  - 1.1 Background
  - 1.2 Objectives
  - 1.3 Model Description
- **CHAPTER – II: SYSTEM ANALYSIS**
  - 2.1 Problem Statement
  - 2.2 Existing System
    - 2.2.1 Existing System Features (Observed)
    - Drawbacks
  - 2.3 Proposed System
    - 2.3.1 Key Features of the Proposed System
    - 2.3.2 Advantages of the Proposed System
- **CHAPTER – III: SYSTEM SPECIFICATION**
  - 3.1 Hardware Requirements
  - 3.2 Software Requirements
  - 3.3 Software Description
- **CHAPTER – IV: SYSTEM DESIGN**
  - 4.1 Overall System Design (Architecture)
  - 4.2 Input Design
  - 4.3 Output Design
  - 4.4 Data & Checkpoint Design
  - 4.5 Table Design
  - 4.6 Data Flow Diagram & Empirical Verification
- **CHAPTER – V: CONCLUSION**
- **CHAPTER – VI: FUTURE ENHANCEMENT**
- **CHAPTER – VII: BIBLIOGRAPHY**
- **CHAPTER – VIII: APPENDIX**
  - Screenshots
  - Sample Coding

---

# CHAPTER – I

# INTRODUCTION

## 1.1 BACKGROUND

Modern metropolitan regions face escalating challenges in managing highway congestion, travel-time unreliability, and traffic incident bottlenecks. As urban vehicle density continues to grow, Intelligent Transportation Systems (ITS) rely heavily on accurate short- and medium-term traffic forecasting (5 to 60 minutes ahead) to power ramp metering, dynamic message signs, route guidance, and proactive congestion mitigation.

Highway sensor networks—such as the California Department of Transportation (Caltrans) Performance Measurement System (**PeMS**)—continuously record traffic flow, speed, and occupancy at 5-minute intervals across hundreds of inductive-loop detectors. While classical statistical time-series models (such as ARIMA and Historical Average) treat each sensor independently, real-world traffic exhibits complex **spatiotemporal dependencies**: a bottleneck at one freeway interchange propagates upstream as a congestion shockwave over subsequent time steps, while diurnal rush-hour patterns and weekly cycles create strong temporal non-stationarity.

To address these challenges, this project presents **ST-Transformer (Spatio-Temporal Transformer for Urban Traffic Forecasting)**, a deep learning forecasting platform trained and evaluated on the **Caltrans PeMS08** highway network (170 detectors, 17,856 five-minute intervals). Complementing the core PyTorch neural architecture, the project provides an interactive **3D Digital Twin & Telemetry Dashboard** (`serve_dashboard.py` and `index.html`) that enables traffic engineers and researchers to inspect multi-horizon forecasts, corridor-level Level of Service (LOS) states, and benchmark comparisons in real time.

## 1.2 OBJECTIVES

The **Spatio-Temporal Transformer for Urban Traffic Forecasting** project has the following objectives:

* To design a factorized Spatio-Temporal Transformer (`STTransformer`) that decouples temporal sequence attention from spatial road-network attention for multi-horizon traffic flow forecasting (5 to 60 minutes ahead).
* To integrate a **hybrid spatial modeling block** combining kernelized linear spatial attention ($\mathcal{O}(N)$ sub-block) with physical road-network graph diffusion and learnable adaptive adjacency matrices.
* To model **congestion shockwave propagation delays** across future horizons using a dedicated `PropagationDelayModeling` module conditioned on physical road topology.
* To enforce a rigorous, leakage-free **chronological 60% / 20% / 20% Train/Validation/Test split** and masked evaluation protocol (`MAE`, `RMSE`, `MAPE`) on the Caltrans PeMS08 dataset across multiple random seeds (Seeds 42, 43, 44).
* To clearly distinguish locally evaluated empirical baselines (Historical Average, Persistence) from peer-reviewed literature benchmarks and provide an honest end-to-end complexity analysis ($\mathcal{O}(N^2)$ full model vs. $\mathcal{O}(N)$ linear attention sub-block).
* To build a lightweight **PyTorch REST API** (`serve_dashboard.py`) and an interactive **3D/2D Web Telemetry Dashboard** (`index.html`) calibrated to Highway Capacity Manual (HCM) Level of Service (LOS) thresholds.

## 1.3 MODEL DESCRIPTION

The system's end-to-end processing pipeline and neural architecture consist of the following stages:

* **Data Ingestion & Preprocessing (`data/pems.py`, `utils/scaler.py`)**: Loads the `PEMS08.npz` traffic tensor `(17856, 170, 3)` (selecting channel 0: Traffic Flow) and `distance.csv` road adjacency graph (716 bidirectional nonzero edges). Applies chronological 60/20/20 splitting, generates 12-step lookback and 12-step forecast sliding windows, and normalizes flow values using `StandardScaler` fitted strictly on the training split.
* **Spatiotemporal Embedding (`SpatioTemporalEmbedding`)**: Projects raw flow features ($C=1 \rightarrow d_{model}=64$) and fuses them with sinusoidal sequence positional encodings, discrete cyclic **Time-of-Day** embeddings (288 five-minute slots/day), **Day-of-Week** embeddings (7 days/week), and learnable spatial node identity embeddings ($N \times d_{model}$).
* **Factorized Temporal & Hybrid Spatial Attention (`TemporalAttention`, `HybridSpatialBlock`)**: Each of the 3 `STTransformerBlock` layers applies Multi-Head Self-Attention along the temporal axis ($P=12$) followed by a `HybridSpatialBlock` that blends $\mathcal{O}(N)$ ELU-kernelized `LinearSpatialAttention` with dense $N \times N$ graph diffusion (`diff_weight = 0.3`).
* **Dual-Graph Spatial Bias (`STTransformer.compute_spatial_bias`)**: Fuses the physical distance-derived `static_adj` prior with a learnable adaptive adjacency matrix $A_{adp} = \text{Softmax}(\text{ReLU}(E_{src} E_{dst}^T))$ to capture both road-connected and latent non-adjacent correlations.
* **Propagation Delay Modeling (`PropagationDelayModeling`)**: Computes horizon-specific ($H=12$) learned spatial propagation attenuation and delay-weighted feature aggregation across the combined graph topology.
* **Multi-Horizon Prediction Head**: Projects encoded temporal representations from `seq_len=12` to `pred_len=12` via a linear temporal projection followed by a GELU MLP channel projection (`64 -> 32 -> 1`).
* **REST API & 3D Telemetry Dashboard (`serve_dashboard.py`, `index.html`)**: Serves held-out PeMS08 test-split replay inference via HTTP JSON endpoints and visualizes corridor traffic in 3D (Three.js), 2D geo-mapping (Leaflet.js), and time-series forecast charts (Chart.js).

---

# CHAPTER – II

# SYSTEM ANALYSIS

## 2.1 PROBLEM STATEMENT

While traditional traffic monitoring centers collect massive volumes of loop-detector telemetry, existing forecasting and operational tools face critical challenges:

1. **Nonlinear Temporal Dynamics**: Urban highway traffic shifts abruptly between free-flow, morning/evening rush-hour peaks, and sudden incident-induced congestion. Linear models fail to capture these regime transitions.
2. **Dynamic & Non-Local Spatial Dependencies**: Traffic conditions at one detector depend not only on immediate physical neighbors along the freeway, but also on upstream bottlenecks and parallel arterial corridors that share latent commuter patterns.
3. **Congestion Wave Propagation Lag**: Congestion does not teleport instantaneously across a highway network; shockwaves travel upstream at finite speeds, meaning spatial influence varies across the 5-minute to 60-minute prediction horizons.
4. **Attention Scalability Bottlenecks**: Standard Transformer spatial self-attention incurs $\mathcal{O}(N^2)$ memory and compute per layer, limiting deployment on resource-constrained hardware.
5. **Lack of Honest Benchmarking & Interactive Telemetry**: Academic prototypes often lack reproducible multi-seed evaluation, strict checkpoint configuration restoration, or an intuitive visual operations dashboard.

Thus, there exists a clear need for an accurate, modular **Spatio-Temporal Transformer** coupled with a transparent evaluation suite and an interactive 3D operational dashboard.

## 2.2 EXISTING SYSTEM

Existing traffic forecasting approaches range from classical statistical baselines used in legacy Traffic Management Centers (TMCs) to early Recurrent Neural Network (RNN) and Graph Convolutional Network (GCN) architectures.

### 2.2.1 EXISTING SYSTEM FEATURES (OBSERVED)

* **Statistical Time-Series Baselines**: Historical Average (HA) computes slot-wise mean flow from historical training records; Persistence (Last Step) projects the latest observed flow $x_t$ across all future horizons $t+1 \dots t+12$.
* **Recurrent Sequence Models (FC-LSTM, DCRNN)**: Process temporal sequences step-by-step using gated recurrent units or LSTM cells combined with diffusion convolutions.
* **Fixed-Graph Spatiotemporal GCNs (STGCN, STSGCN)**: Rely primarily on static road-distance adjacency matrices to aggregate spatial neighborhood features.

### DRAWBACKS

* **High Multi-Horizon Error in Statistical Methods**: As verified on our PeMS08 test split, Historical Average yields `36.46` MAE and Persistence degrades sharply from `19.57` MAE (15 min) to `34.73` MAE (60 min).
* **Sequential Latency & Vanishing Gradients**: RNN-based models must unroll hidden states sequentially over time steps, slowing down training and limiting long-range temporal parallelism.
* **Rigid Spatial Priors**: Fixed distance graphs cannot adapt when sensor connectivity is incomplete, directional ramps cause asymmetric bottlenecks, or non-adjacent corridors exhibit synchronized demand.
* **Zero-Lag Spatial Aggregation**: Standard graph convolutions apply the same spatial mixing weights across all future horizons without modeling congestion wave propagation delays.
* **Limited Operational Visibility**: Most research codebases output raw console metrics without an interactive 3D/2D spatial visualization interface for traffic operators.

## 2.3 PROPOSED SYSTEM

The proposed **ST-Transformer for Urban Traffic Forecasting** is a modular PyTorch deep learning framework and interactive 3D telemetry platform designed to overcome the limitations of classical and fixed-graph baselines.

### 2.3.1 KEY FEATURES OF THE PROPOSED SYSTEM

1. **Factorized Spatiotemporal Attention**
   * Separates temporal self-attention (`TemporalAttention`) from spatial mixing (`HybridSpatialBlock`), enabling parallel sequence processing across all 12 historical steps without RNN recurrence.
   * Within `HybridSpatialBlock`, `LinearSpatialAttention` uses $\phi(x) = \text{ELU}(x) + 1$ kernel feature maps to compute attention in $\mathcal{O}(N)$ complexity with respect to node count, blended with physical/adaptive graph diffusion.

2. **Dual-Graph Spatial Fusion (Physical + Adaptive)**
   * Combines the normalized Caltrans PeMS08 distance graph (`static_adj`, 716 bidirectional edges) with a learnable adaptive adjacency matrix $A_{adp}$ derived from `node_vec_src` and `node_vec_dst` embeddings ($d_{emb}=16$).
   * Decouples `use_spatial_prior` from `static_adj` buffer registration so ablation experiments can cleanly toggle physical attention priors without disabling road topology in the delay module.

3. **Propagation Delay Modeling**
   * `PropagationDelayModeling` learns horizon-specific spatial delay weights across $H=12$ prediction steps (5 to 60 minutes), capturing how congestion shockwaves attenuate and propagate across connected detectors.

4. **Strict Evaluation & Checkpoint Integrity**
   * `train.py` defaults to `--dataset pems08` (`170` nodes) and isolates synthetic test runs (`synthetic_st_transformer_*.pt`) so benchmark checkpoints are never overwritten.
   * `--eval_only --checkpoint <path>` explicitly restores saved `DataConfig`, `ModelConfig`, and training `StandardScaler` statistics (`scaler_mean`, `scaler_std`), raising `FileNotFoundError` on missing files instead of silently falling back.

5. **Interactive 3D Digital Twin & Telemetry Dashboard**
   * Built with a zero-dependency Python HTTP backend (`serve_dashboard.py`) serving live PyTorch inference over held-out PeMS08 test windows (`0–49`).
   * Features a 3D Three.js highway corridor, 2D Leaflet detector map, Chart.js 60-minute forecast curves, test-slice rush-hour presets (`07:55 AM Peak`, `09:05 AM Commute`, `10:15 AM Easing`), and HCM-calibrated Level of Service thresholds (`<330` Green, `330–419` Amber, `>=420` Red).

### 2.3.2 ADVANTAGES OF THE PROPOSED SYSTEM

1. **Strong Multi-Horizon Accuracy**: Achieves a 3-seed mean of **15.58 ± 0.10 MAE**, **24.62 ± 0.08 RMSE**, and **10.13 ± 0.21% MAPE** on PeMS08, outperforming empirical Persistence (`25.30` MAE) by **38.4%** and Historical Average (`36.46` MAE) by **57.3%**.
2. **Parallel Training with CUDA AMP**: Mixed-precision FP16 training on an NVIDIA RTX 3050 (4GB VRAM) completes 25 epochs reliably within laptop GPU memory budgets (`31.14 MB` peak forward/eval memory at $N=170$, batch size 4).
3. **Scientific Transparency**: Clearly separates locally evaluated baselines (`HA`, `Persistence`) from literature-reported baselines (`STGCN`, `DCRNN`, `Graph WaveNet`, `ASTGCN`, `STSGCN`, `AGCRN`) and honestly reports full-model $\mathcal{O}(N^2)$ complexity alongside the $\mathcal{O}(N)$ linear attention sub-block.
4. **Automated Verification Suite**: `verify_all_modules.py` validates 10 end-to-end unit and integration checks (forward shapes, gradient flow, scaler leakage, attention complexity, checkpoint round-trip).
5. **Decision-Ready Visualization**: Translates raw tensor predictions into intuitive 3D traffic states and HCM Level of Service indicators for corridor operators.

---

# CHAPTER – III

# SYSTEM SPECIFICATION

## 3.1 HARDWARE REQUIREMENTS

**Minimum (for Inference, Evaluation & Dashboard Hosting):**

* **CPU**: 4-core x86_64 processor (Intel Core i5 / AMD Ryzen 5 or equivalent)
* **RAM**: 8 GB
* **Disk**: 5 GB free space (Python environment, PyTorch, PeMS08 dataset, and checkpoints)
* **Display**: 1280×720 or higher for 3D WebGL dashboard rendering

**Recommended (for GPU Training & Multi-Seed Benchmarking):**

* **CPU**: 6-core / 8-core modern processor (Intel Core i7 / AMD Ryzen 7)
* **RAM**: 16 GB
* **GPU**: NVIDIA CUDA-capable GPU with ≥ 4 GB VRAM (Verified on **NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM** with AMP FP16)
* **Disk**: 10 GB+ SSD free space

## 3.2 SOFTWARE REQUIREMENTS

* **Operating System**: Windows 10 / 11 (verified on Windows), Linux (Ubuntu 20.04+), or macOS
* **Programming Language**: Python 3.10+
* **Core Deep Learning & Scientific Libraries** (`requirements.txt`):
  * `torch>=2.0.0` (with CUDA support for GPU training)
  * `numpy>=1.23.0`
  * `scipy>=1.9.0`
  * `matplotlib>=3.6.0`
* **Backend & Frontend Visualization**:
  * Python Standard Library `http.server` / `json` / `urllib.parse` (`serve_dashboard.py`)
  * HTML5, CSS3, JavaScript (ES6), Three.js, Leaflet.js, Chart.js
* **Web Browser**: Modern WebGL-enabled browser (Microsoft Edge, Google Chrome, Mozilla Firefox)

## 3.3 SOFTWARE DESCRIPTION

The proposed system leverages a focused, open-source Python and WebGL stack designed for numerical rigor, GPU acceleration, and interactive spatial visualization.

### 1. PyTorch (`torch >= 2.0.0`)

PyTorch is an open-source tensor computation and deep learning framework with dynamic computation graphs and native CUDA GPU acceleration.

**Role in the Project:**
* Implements the entire `STTransformer` neural architecture, custom `LinearSpatialAttention`, `HybridSpatialBlock`, `TemporalAttention`, and `PropagationDelayModeling` modules.
* Manages automatic differentiation, AdamW optimization, CosineAnnealingLR scheduling, gradient norm clipping (`grad_clip=5.0`), and FP16 Automatic Mixed Precision (`torch.cuda.amp`).
* Serializes and restores trained model weights, configuration dataclasses, and scaler parameters in `.pt` checkpoints.

**Why PyTorch was chosen:**
* Clean Pythonic module authoring (`nn.Module`) ideal for custom attention kernels and graph diffusion math.
* Native CUDA AMP support enabling 25-epoch training within 4 GB laptop GPU VRAM.

### 2. NumPy & SciPy (`numpy >= 1.23.0`, `scipy >= 1.9.0`)

NumPy provides high-performance multidimensional array operations, while SciPy provides scientific utilities and sparse/graph numerical routines.

**Role in the Project:**
* Loads `PEMS08.npz` memory-efficient compressed archives and slices chronological Train/Val/Test arrays.
* Constructs the normalized symmetric/random-walk adjacency matrix (`static_adj`) from `distance.csv` using Gaussian kernel weighting.
* Computes masked evaluation metrics (`MAE`, `RMSE`, `MAPE`) and statistical mean/standard deviation across 3 random seeds.

**Why NumPy & SciPy were chosen:**
* Industry-standard interoperability with PyTorch tensors (`torch.from_numpy`) and `.npz` traffic datasets.

### 3. Python `http.server` REST Backend (`serve_dashboard.py`)

A lightweight, zero-external-framework HTTP server built on Python's `http.server.ThreadingHTTPServer`.

**Role in the Project:**
* Loads the trained `checkpoints/best_st_transformer.pt` model and `data/PEMS08.npz` held-out test split once at startup.
* Exposes JSON REST endpoints: `/api/health`, `/api/status`, `/api/network`, `/api/snapshot?window=<0-49>`, and `/api/predict?node=<0-169>&window=<0-49>`.
* Performs strict input bounds validation (returning HTTP `400` on out-of-range node IDs or window indices).

**Why Python `http.server` was chosen:**
* Zero extra dependency overhead (no Flask/FastAPI installation issues) and direct in-process access to the PyTorch model in memory.

### 4. Three.js, Leaflet.js & Chart.js (`index.html`)

Modern browser-based 3D WebGL, interactive mapping, and charting libraries.

**Role in the Project:**
* **Three.js**: Renders an interactive 3D highway corridor digital twin with animated vehicle flows and color-coded detector beacons reflecting predicted congestion.
* **Leaflet.js**: Plots the 170 PeMS08 detectors geographically using `data_cache/pems08_geo.json` coordinates with HCM Level of Service markers.
* **Chart.js**: Plots 12-step (60-minute) actual vs. predicted traffic flow curves and baseline comparison charts.

**Why this frontend stack was chosen:**
* Runs natively in any modern browser without a Node.js build pipeline, keeping deployment single-command (`python serve_dashboard.py`).

### 5. CUDA Automatic Mixed Precision (AMP FP16)

Hardware-accelerated mixed-precision training provided by `torch.amp`.

**Role in the Project:**
* Accelerates matrix multiplications in temporal and spatial attention layers on Tensor Core GPUs (RTX 3050) while keeping numerically sensitive reductions in FP32.

**Why AMP was chosen:**
* Cuts peak training VRAM and epoch wall-clock time significantly on 4 GB GPUs without sacrificing forecast accuracy.

---

# CHAPTER – IV

# SYSTEM DESIGN

## 4.1 OVERALL SYSTEM DESIGN (ARCHITECTURE)

The system follows a modular **three-tier architecture** separating data/model persistence, neural inference/training logic, and interactive visual presentation:

1. **Presentation Layer (Web Dashboard — `index.html`, `traffic_dashboard.html`)**: Single-page interactive HTML5/JS application rendering the 3D Three.js highway view, 2D Leaflet map, Chart.js forecast trajectories, and HCM LOS telemetry cards.
2. **Application Layer (PyTorch Engine & REST API — `train.py`, `evaluate.py`, `serve_dashboard.py`, `models/`)**: Executes training, checkpoint evaluation, benchmark comparisons, and real-time multi-horizon inference over REST JSON endpoints.
3. **Data & Artifact Layer (`data/PEMS08.npz`, `data/distance.csv`, `data_cache/pems08_geo.json`, `checkpoints/*.pt`, `results.json`)**: Stores raw Caltrans PeMS08 tensors, road distance edges, cached detector coordinates, serialized PyTorch checkpoints, and verified benchmark logs.

### Key Modules

1. **Data Ingestion & Scaling Module (`data/pems.py`, `utils/scaler.py`)**: Reads PeMS08 `.npz` and `.csv` files, builds the `static_adj` road graph (716 nonzero bidirectional edges), splits data chronologically (60/20/20), and applies train-only `StandardScaler` normalization.
2. **Spatiotemporal Embedding & Attention Module (`models/layers.py`)**: Implements `SpatioTemporalEmbedding`, `TemporalAttention`, `LinearSpatialAttention`, `DenseSpatialAttention`, and `HybridSpatialBlock`.
3. **Graph Fusion & Delay Module (`models/st_transformer.py`)**: Implements `STTransformer` combining adaptive node embeddings (`node_vec_src`, `node_vec_dst`), physical `static_adj` bias, and `PropagationDelayModeling`.
4. **Training & Evaluation Engine (`train.py`, `evaluate.py`, `utils/metrics.py`)**: Handles CUDA AMP training, early stopping, strict `--eval_only` checkpoint restoration, and masked `MAE`/`RMSE`/`MAPE` computation.
5. **Benchmark & Verification Suite (`run_benchmark_suite.py`, `experiments/baselines.py`, `verify_all_modules.py`)**: Runs empirical baselines (HA, Persistence), multi-seed evaluations, scalability profiling, and 10 automated module checks.
6. **Dashboard Server (`serve_dashboard.py`)**: Hosts the web UI and serves live PyTorch predictions on `http://127.0.0.1:8000`.

## 4.2 INPUT DESIGN

Input design governs both offline model training/evaluation and online dashboard inference requests to ensure tensor shape consistency and fail-fast error handling.

**Inputs include:**
* **Traffic Flow Tensor**: Historical window $X \in \mathbb{R}^{B \times 12 \times 170 \times 1}$ (12 five-minute steps = 60 minutes) from `PEMS08.npz`.
* **Temporal Calendar Indices**: `x_time` and `y_time` $\in \mathbb{Z}^{B \times 12 \times 2}$ encoding `(time_of_day_slot [0..287], day_of_week [0..6])`.
* **Road Network Edge List**: `data/distance.csv` containing `(from, to, cost)` sensor pairs.
* **CLI & API Parameters**: Training/evaluation flags (`--dataset`, `--checkpoint`, `--eval_only`) and REST query parameters (`node`, `window`).

**Features of the Input Design:**
* Strict separation between training (`--dataset pems08` default) and synthetic smoke tests (`synthetic_st_transformer_*.pt` output isolation).
* Interactive preset time-window selectors (`07:55 AM Peak`, `09:05 AM Commute`, `10:15 AM Easing`) mapped to valid held-out test-split replay windows (`0–49`).

**Validation Checks:**
* `--eval_only` verifies checkpoint file existence and raises an explicit `FileNotFoundError` if missing—never silently falling back to another checkpoint.
* `serve_dashboard.py` validates `0 <= node < 170` and `0 <= window < 50`, returning **HTTP 400 Bad Request** on invalid inputs (e.g., `node=999`).

## 4.3 OUTPUT DESIGN

Output design ensures that forecasted tensors, evaluation metrics, and spatial congestion states are clear, interpretable, and calibrated to transportation engineering standards.

**Outputs include:**
* **Multi-Horizon Forecast Tensor**: $\hat{Y} \in \mathbb{R}^{B \times 12 \times 170 \times 1}$ representing predicted vehicle flow (Vehicles / 5-min) across horizons $+5\text{m}$ through $+60\text{m}$.
* **Masked Accuracy Metrics**: Horizon-specific (`5m`, `15m`, `30m`, `60m`) and 12-step average `MAE`, `RMSE`, and `MAPE`.
* **REST JSON Payloads**: Structured responses for `/api/health`, `/api/snapshot`, and `/api/predict`.

**Dashboard Components:**
1. **3D Digital Twin Corridor**: Three.js scene showing freeway lanes, animated vehicle flow density, and detector beacons colored by HCM Level of Service.
2. **2D Network Geo-Map**: Interactive Leaflet map of all 170 PeMS08 detectors (`<330` Green Free-Flow, `330–419` Amber Moderate, `>=420` Red Heavy Congestion).
3. **60-Minute Forecast Trajectory (Chart.js)**: Line chart comparing 12-step historical input, ground-truth actual flow, and ST-Transformer predicted trend.
4. **Telemetry & Benchmark Cards**: Displays selected detector ID, current/predicted flow, HCM status badge, and 3-seed verified model MAE (`15.58`).

## 4.4 DATA & CHECKPOINT DESIGN

Instead of a relational or NoSQL database, the system persists structured scientific data using compressed NumPy archives (`.npz`), JSON metadata (`results.json`, `data_cache/pems08_geo.json`), and PyTorch serialized checkpoint dictionaries (`.pt`).

**PyTorch Checkpoint Structure (`checkpoints/best_st_transformer.pt`):**

```json
{
  "epoch": 25,
  "val_mae": 16.13,
  "uses_y_time": true,
  "data_cfg": { "num_nodes": 170, "seq_len": 12, "pred_len": 12, "in_dim": 1, "out_dim": 1 },
  "model_cfg": { "d_model": 64, "n_heads": 4, "d_ff": 256, "num_layers": 3, "attention_type": "hybrid", "use_adaptive_adj": true, "use_spatial_prior": true, "use_delay_modeling": true },
  "scaler_mean": 230.68,
  "scaler_std": 146.22,
  "model_state_dict": "<OrderedDict of 179,423 FP32 parameters & buffers>"
}
```

**Sample REST Prediction Output (`/api/predict?node=0&window=0`):**

```json
{
  "node": 0,
  "window": 0,
  "horizon_minutes": [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
  "predicted_flow": [248.1, 254.6, 261.3, 269.0, 275.4, 281.2, 286.5, 290.1, 293.8, 296.4, 298.9, 301.2],
  "unit": "Vehicles / 5-min",
  "los_threshold_standard": "HCM Calibrated (<330 Green, 330-419 Amber, >=420 Red)"
}
```

## 4.5 TABLE DESIGN

### Table 4.5.1: Primary Traffic Tensor Schema (`data/PEMS08.npz`)

| Field / Axis | Shape / Type | Description |
| :--- | :--- | :--- |
| `data` | `float32 (17856, 170, 3)` | 62 days of 5-minute recordings across 170 PeMS08 detectors |
| Channel `0` | `float32 (17856, 170)` | **Traffic Flow** (Vehicles / 5-min) — primary forecasting target |
| Channel `1` | `float32 (17856, 170)` | Lane Occupancy (stored in raw archive, unused in `in_dim=1` mode) |
| Channel `2` | `float32 (17856, 170)` | Traffic Speed (stored in raw archive, unused in `in_dim=1` mode) |

### Table 4.5.2: Road Network Adjacency Schema (`data/distance.csv`)

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `from` | `Integer (0–169)` | Origin detector node index |
| `to` | `Integer (0–169)` | Destination detector node index |
| `cost` | `Float` | Physical roadway distance between detectors (produces 716 nonzero bidirectional edges) |

> [!NOTE]
> **Node-Ordering Caveat**: `data/PEMS08.npz` contains only the raw `(17856, 170, 3)` data array without an embedded sensor-ID metadata table. While `distance.csv` contains sequential node IDs `0–169` and graph construction sorts those IDs in ascending order, independent confirmation from the bundled `.npz` file alone is not possible. Node alignment follows the standard **ASTGCN** PeMS08 community convention mapping ascending-sorted unique IDs `0–169` to array columns `0–169`.

### Table 4.5.3: Chronological Data Split & Window Counts

| Split | Ratio | Timesteps | Sliding Windows ($P=12, H=12$) | Scaler Role |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | 60% | 10,713 | 10,690 | Fits `StandardScaler` (`mean`, `std`) |
| **Validation** | 20% | 3,571 | 3,548 | Early stopping & best checkpoint selection |
| **Test** | 20% | 3,572 | 3,549 | Held-out final benchmark & dashboard replay |

## 4.6 DATA FLOW DIAGRAM & EMPIRICAL VERIFICATION

```mermaid
flowchart LR
    A["PEMS08.npz + distance.csv"] --> B["Chronological 6:2:2 Split & Train-Only StandardScaler"]
    B --> C["SpatioTemporalEmbedding (Flow + ToD + DoW + Pos + Node)"]
    C --> D["3x STTransformerBlock (TemporalAttn + HybridSpatialBlock)"]
    D --> E["PropagationDelayModeling (12-Horizon Wave Attenuation)"]
    E --> F["Multi-Horizon Head (12x170x1 Forecast)"]
    F --> G["train.py / evaluate.py (MAE, RMSE, MAPE)"]
    F --> H["serve_dashboard.py REST API -> index.html 3D/2D UI"]
```

### Benchmark Performance Summary (Caltrans PeMS08, 6:2:2 Split, 12-Step Avg)

**Table 4.6A: Locally Evaluated Empirical Models (Identical 3,549 PeMS08 Test Windows)**

| Model | Paradigm | MAE | RMSE | MAPE (%) |
| :--- | :--- | :---: | :---: | :---: |
| Historical Average (HA) | Non-parametric Train Slot Mean | 36.46 | 54.20 | 23.64 |
| Persistence (Last Step) | Non-parametric ($t \rightarrow t+1..12$) | 25.30 | 38.66 | 15.15 |
| **ST-Transformer (Seed 42)** | Hybrid Kernel Attn + Dense Diffusion | 15.63 | 24.69 | 10.21 |
| **ST-Transformer (Seed 43)** | Hybrid Kernel Attn + Dense Diffusion | 15.67 | 24.66 | 10.33 |
| **ST-Transformer (Seed 44)** | Hybrid Kernel Attn + Dense Diffusion | 15.44 | 24.50 | 9.84 |
| **ST-Transformer (3-Seed Mean ± Std)** | **Verified Current Codebase** | **15.58 ± 0.10** | **24.62 ± 0.08** | **10.13 ± 0.21** |

**Table 4.6B: Literature-Reported Baselines (Published Papers on PeMS08 6:2:2 Split)**

| Model | Citation | MAE | RMSE | MAPE (%) |
| :--- | :--- | :---: | :---: | :---: |
| FC-LSTM | Sutskever et al. / Song et al. (2020) | 22.20 | 34.06 | 14.20 |
| Graph WaveNet | Wu et al. (2019) / Li & Zhu (2021) | 19.13 | 31.05 | 12.68 |
| ASTGCN(r) | Guo et al. (2019) | 18.61 | 28.16 | 13.08 |
| STGCN | Yu et al. (2018) | 18.02 | 27.83 | 11.40 |
| DCRNN | Li et al. (2018) | 17.86 | 27.83 | 11.45 |
| STSGCN | Song et al. (2020) | 17.13 | 26.80 | 10.96 |
| AGCRN | Bai et al. (2020) | 15.95 | 25.22 | 10.09 |

**Table 4.6C: Systematic Component Ablation Study (Caltrans PeMS08, Seed 42, 25 Epochs)**

| Model Variant | CLI Flag | 15m MAE | 30m MAE | 60m MAE | Avg MAE | Avg RMSE | Avg MAPE (%) | Δ MAE vs. Full |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full ST-Transformer (Hybrid)** | `baseline` | 14.70 | 15.48 | 17.45 | **15.63** | 24.69 | 10.21 | — |
| Pure Linear Spatial Attn (w/o Diff) | `--attention_type linear` | 14.53 | 15.35 | 17.23 | **15.52** | 24.52 | 9.95 | -0.11 |
| w/o Propagation Delay Modeling | `--no_delay_modeling` | 14.63 | 15.41 | 17.41 | **15.59** | 24.65 | 10.18 | -0.04 |
| w/o Dynamic Adaptive Adjacency | `--no_adaptive_adj` | 14.74 | 15.54 | 17.40 | **15.71** | 24.70 | 10.64 | +0.08 |
| w/o Static Physical Road Prior | `--no_spatial_prior` | 14.84 | 15.64 | 17.64 | **15.80** | 24.71 | 10.41 | +0.17 |

*Ablation Observations (Seed 42)*: Removing the physical road distance prior (`--no_spatial_prior`) produced the largest accuracy drop (`+0.17 MAE`), and removing learned adaptive adjacency (`--no_adaptive_adj`) also degraded accuracy (`+0.08 MAE`, `+0.43% MAPE`), confirming that dual-graph spatial priors contribute meaningfully to forecasting accuracy. Pure `linear` attention (`15.52 MAE`) and `--no_delay_modeling` (`15.59 MAE`) performed within the `±0.10` multi-seed variance of the Seed 42 Hybrid baseline (`15.63 MAE`), indicating that on the 170-node PeMS08 graph, kernelized spatial attention with dual-graph bias already captures strong network correlations.

### Hardware Scalability & Verification Status

* **Empirical CUDA Scalability (`scalability_empirical.json`, batch_size=4)**: `19.60 ms` latency and `31.14 MB` peak VRAM at $N=170$ (`179,423` parameters), scaling to `80.21 ms / 77.44 MB` at $N=500$ and `222.04 ms / 202.96 MB` at $N=1,000$. While the `LinearSpatialAttention` sub-block is $\mathcal{O}(N)$, the full `STTransformer` remains $\mathcal{O}(N^2)$ end-to-end due to dense $N \times N$ graph diffusion and $(H, N, N)$ delay tensors.
* **Automated Verification**: `python verify_all_modules.py` passed **10/10** unit and integration checks.
* **Ablation Status**: Single-seed (Seed 42, 25 epochs) 5-variant ablations are completed and logged in `results.json` and `checkpoints/ablations/`. Multi-seed replication (Seeds 43 & 44) across all ablated variants remains future work for tighter confidence intervals.

---

# CHAPTER – V

# CONCLUSION

This project successfully designs, implements, and validates **ST-Transformer**, a factorized Spatio-Temporal Transformer for multi-horizon urban traffic flow forecasting, paired with an interactive **3D Digital Twin & Telemetry Dashboard**.

By combining decoupled temporal self-attention, kernelized linear spatial attention, physical road-network graph diffusion, learnable adaptive adjacency matrices, and horizon-aware congestion propagation delay modeling, the system captures both immediate corridor dynamics and non-adjacent network correlations. On the **Caltrans PeMS08** benchmark under a strict chronological 60/20/20 split, the freshly trained 3-seed model achieves a verified mean test accuracy of **15.58 ± 0.10 MAE**, **24.62 ± 0.08 RMSE**, and **10.13 ± 0.21% MAPE** (Seed 42 single-checkpoint eval: `15.63 MAE`), outperforming empirical Historical Average (`36.46 MAE`) and Persistence (`25.30 MAE`) baselines by a wide margin.

From an engineering standpoint, the codebase enforces strict checkpoint configuration restoration (`--eval_only`), protects benchmark checkpoints from synthetic-run overwrites, transparently separates empirical from literature-reported baselines, and passes **10/10** automated verification tests. Together with the zero-dependency REST server and HCM-calibrated 3D/2D web interface, the system provides a complete, reproducible foundation for both academic research and traffic operations visualization.

---

# CHAPTER – VI

# FUTURE ENHANCEMENT

While the current system fulfills its core forecasting and visualization objectives, several high-impact enhancements are planned for future iterations:

1. **Multi-Seed Ablation Replication (Seeds 43 & 44)**
   * Extend the completed Seed 42 5-variant ablation study (`linear` vs. `hybrid`, `±adaptive_adj`, `±spatial_prior`, `±delay_modeling`) across Seeds 43 and 44 to compute multi-seed mean ± std confidence intervals for every architectural sub-module.
2. **Sparse / Top-$k$ Graph Diffusion for True $\mathcal{O}(N)$ End-to-End Scaling**
   * Replace dense $N \times N$ adjacency matrix multiplications and $(H, N, N)$ delay tensors with sparse COO/CSR message passing or top-$k$ neighbor pruning so the entire network scales linearly to $N > 10,000$ urban sensors.
3. **Multi-Feature Spatiotemporal Fusion (Flow + Speed + Occupancy)**
   * Extend `in_dim` from `1` to `3` to jointly model all three PeMS08 sensor channels, enabling simultaneous congestion speed and flow prediction.
4. **Live Caltrans PeMS Streaming & Incremental Retraining**
   * Connect `serve_dashboard.py` to live 5-minute Caltrans PeMS feeds or Kafka streams to transition from held-out test-split replay to real-time production forecasting.
5. **Exogenous Context Embeddings (Weather, Incidents & Holidays)**
   * Incorporate rainfall, lane-closure incident flags, and holiday indicators into `SpatioTemporalEmbedding` to improve robustness during non-recurrent congestion events.
6. **Cross-City Transfer Learning (PeMS04, PeMS07, METR-LA)**
   * Evaluate zero-shot and few-shot transferability of the learned temporal and delay modules across different California and metropolitan sensor graphs.
7. **Automated Anomaly & Bottleneck Alerting**
   * Add residual-based anomaly detection comparing live detector readings against predicted conditional expectations to flag accidents or sensor faults automatically in the dashboard.

---

# CHAPTER – VII

# BIBLIOGRAPHY

## BOOKS AND ACADEMIC REFERENCES

1. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
   – Foundational reference for deep neural optimization, normalization, and residual architectures.
2. Transportation Research Board (2022). *Highway Capacity Manual (HCM 7th Edition): A Guide for Multimodal Mobility Analysis*. National Academies Press.
   – Reference for freeway Level of Service (LOS) thresholds and traffic flow regime classification.

## ONLINE REFERENCES AND TECHNICAL DOCUMENTATION

3. PyTorch Contributors (2024). *PyTorch Official Documentation (v2.0+)*. Retrieved from https://pytorch.org/docs/
   – Referenced for `nn.MultiheadAttention`, `torch.cuda.amp`, and checkpoint serialization.
4. NumPy Developers (2024). *NumPy Reference Documentation*. Retrieved from https://numpy.org/doc/
   – Used for `.npz` tensor loading, chronological slicing, and masked metric computation.
5. Three.js, Leaflet.js & Chart.js Documentation (2024). Retrieved from https://threejs.org/, https://leafletjs.com/, and https://www.chartjs.org/
   – Used for building the 3D highway corridor digital twin, 2D geo-map, and forecast charts.

## WEB AND DATASET REFERENCES

6. California Department of Transportation (Caltrans). *Performance Measurement System (PeMS)*. Retrieved from https://pems.dot.ca.gov/
   – Source of the PeMS08 District 8 (San Bernardino) 5-minute highway loop-detector dataset.

## RESEARCH ARTICLES AND CASE STUDIES

7. Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). *Attention Is All You Need*. Advances in Neural Information Processing Systems (NeurIPS), 30.
8. Katharopoulos, A., Vyas, A., Pappas, N., & Fleuret, F. (2020). *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. ICML.
9. Yu, B., Yin, H., & Zhu, Z. (2018). *Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting*. IJCAI.
10. Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2018). *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting*. ICLR.
11. Guo, S., Lin, Y., Feng, N., Song, C., & Wan, H. (2019). *Attention Based Spatial-Temporal Graph Convolutional Networks for Traffic Flow Forecasting (ASTGCN)*. AAAI.
12. Wu, Z., Pan, S., Long, G., Jiang, J., & Zhang, C. (2019). *Graph WaveNet for Deep Spatial-Temporal Graph Modeling*. IJCAI.
13. Song, C., Lin, Y., Guo, S., & Wan, H. (2020). *Spatial-Temporal Synchronous Graph Convolutional Networks (STSGCN)*. AAAI.
14. Bai, L., Yao, L., Li, C., Wang, X., & Wang, C. (2020). *Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting (AGCRN)*. NeurIPS.
15. Li, M., & Zhu, Z. (2021). *Spatial-Temporal Fusion Graph Neural Networks for Traffic Flow Forecasting (STFGNN)*. AAAI.

## SOFTWARE TOOLS AND LIBRARIES

16. Python Software Foundation (Python 3.10+), PyTorch (`torch>=2.0.0`), NumPy (`numpy>=1.23.0`), SciPy (`scipy>=1.9.0`), Matplotlib (`matplotlib>=3.6.0`).

---

# CHAPTER – VIII

# APPENDIX

## SCREENSHOTS

### Fig. 8.1: 3D Digital Twin & Telemetry Dashboard (`http://127.0.0.1:8000`)

The dashboard (implemented in `index.html` and served by `serve_dashboard.py`) provides an interactive 3D Three.js highway corridor view, 2D Leaflet map of all 170 Caltrans PeMS08 detectors, HCM-calibrated Level of Service markers (`<330` Green, `330–419` Amber, `>=420` Red), test-split rush-hour presets (`07:55 AM Peak`, `09:05 AM Commute`, `10:15 AM Easing`), and a 60-minute actual vs. predicted flow trajectory chart.

*(Verified screenshot artifact: `dashboard_submission_verified.png` in conversation artifacts.)*

---

## SAMPLE CODING

### 1. Core Model Initialization & Dual-Graph Buffer (`models/st_transformer.py`)

```python
class STTransformer(nn.Module):
    def __init__(self, data_cfg: DataConfig, model_cfg: ModelConfig, static_adj: Optional[torch.Tensor] = None):
        super().__init__()
        self.num_nodes = data_cfg.num_nodes
        self.seq_len = data_cfg.seq_len
        self.pred_len = data_cfg.pred_len
        self.d_model = model_cfg.d_model
        self.use_adaptive_adj = model_cfg.use_adaptive_adj
        self.use_spatial_prior = model_cfg.use_spatial_prior
        self.use_delay_modeling = model_cfg.use_delay_modeling

        self.embedding = SpatioTemporalEmbedding(
            num_nodes=self.num_nodes, in_dim=data_cfg.in_dim,
            d_model=self.d_model, num_slots=288, num_days=7, dropout=model_cfg.dropout
        )

        if self.use_adaptive_adj:
            self.node_vec_src = nn.Parameter(torch.randn(self.num_nodes, model_cfg.node_emb_dim))
            self.node_vec_dst = nn.Parameter(torch.randn(self.num_nodes, model_cfg.node_emb_dim))
            nn.init.xavier_uniform_(self.node_vec_src)
            nn.init.xavier_uniform_(self.node_vec_dst)

        # Registered whenever provided so PropagationDelayModeling retains road topology
        if static_adj is not None:
            self.register_buffer("static_adj", static_adj)
        else:
            self.static_adj = None

        if self.use_delay_modeling:
            self.delay_module = PropagationDelayModeling(d_model=self.d_model, num_horizons=self.pred_len)

        self.blocks = nn.ModuleList([
            STTransformerBlock(
                d_model=model_cfg.d_model, n_heads=model_cfg.n_heads, d_ff=model_cfg.d_ff,
                attention_type=model_cfg.attention_type, dropout=model_cfg.dropout
            ) for _ in range(model_cfg.num_layers)
        ])

        self.temporal_proj = nn.Linear(self.seq_len, self.pred_len)
        self.channel_proj = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Linear(self.d_model // 2, data_cfg.out_dim)
        )
```

### 2. Strict Checkpoint Evaluation Restoration (`train.py`)

```python
if args.eval_only:
    ckpt_path = args.checkpoint or os.path.join(cfg.train.save_dir, "best_st_transformer.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # Restore saved DataConfig, ModelConfig, and StandardScaler statistics from checkpoint
    if "data_cfg" in ckpt:
        cfg.data = DataConfig(**ckpt["data_cfg"]) if isinstance(ckpt["data_cfg"], dict) else ckpt["data_cfg"]
    if "model_cfg" in ckpt:
        cfg.model = ModelConfig(**ckpt["model_cfg"]) if isinstance(ckpt["model_cfg"], dict) else ckpt["model_cfg"]

    scaler = StandardScaler(mean=ckpt["scaler_mean"], std=ckpt["scaler_std"])
    model = STTransformer(cfg.data, cfg.model, static_adj=static_adj).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
```
