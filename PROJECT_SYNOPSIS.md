# PROJECT SYNOPSIS & TECHNICAL SYSTEM REPORT

**Project Title:** Transformer-Based Spatiotemporal Urban Traffic Flow Forecasting Using Factorized Attention and Dynamic Graph Diffusion  
**Domain:** Deep Learning / Intelligent Transportation Systems (ITS) / Spatiotemporal Machine Learning  
**Target Benchmark:** Caltrans PeMS08 Highway Sensor Network (San Bernardino, CA)  
**Academic Year:** 2026 – 2027  

---

## TABLE OF CONTENTS

```text
1. INTRODUCTION
   1.1 Organization Profile (Caltrans & ITS Data Infrastructure)
   1.2 System Specification
       1.2.1 Hardware Configuration
       1.2.2 Software Configuration

2. SYSTEM STUDY
   2.1 Existing System
       2.1.1 Drawbacks of Existing System
   2.2 Proposed System
       2.2.1 Features of Proposed System

3. SYSTEM DESIGN
   3.1 File Design (Directory & Modular Architecture)
   3.2 Input Design (Historical Traffic Tensors & Temporal Calendar Embeddings)
   3.3 Output Design (Multi-Horizon Forecasts & REST API Schema)
   3.4 System Development (Methodology & Pipeline Flow)
   3.5 Description of Modules
       3.5.1 Module 1: Data Ingestion & Scaling Preprocessor
       3.5.2 Module 2: Factorized Spatiotemporal Attention Engine
       3.5.3 Module 3: Dynamic Adaptive Graph Diffusion & Physical Prior
       3.5.4 Module 4: Multi-Horizon Propagation Delay & Wave Attenuation
       3.5.5 Module 5: Reversible De-normalization & Evaluation Engine
       3.5.6 Module 6: PyTorch Replay API & 3D Interactive Telemetry

4. TESTING AND IMPLEMENTATION
   4.1 Unit Testing
   4.2 Integration Testing
   4.3 Performance & Benchmark Testing (3-Seed PeMS08 Evaluation)
   4.4 Empirical Hardware Scalability & Complexity Verification
   4.5 Verification Suite Results (10/10 Test Suites Passed)

5. CONCLUSION
   5.1 Summary of Contributions
   5.2 Future Enhancements

BIBLIOGRAPHY / REFERENCES

APPENDICES
   Appendix A: Data Flow Diagram (DFD Level 0, Level 1, Level 2)
   Appendix B: Table Structure (Tensor & Checkpoint Data Schema)
   Appendix C: Sample Code (Core ST-Transformer & Linear Attention Forward Pass)
   Appendix D: Sample Input (Raw Historical 12-Step Lookback Tensor)
   Appendix E: Sample Output (Multi-Horizon Predictions & REST JSON Payload)
```

---

## 1. INTRODUCTION

### 1.1 Organization Profile (Caltrans & ITS Data Infrastructure)
Urban road transport systems form the critical backbone of contemporary economic productivity. However, severe traffic congestion results in massive global fuel wastage, escalated carbon emissions, and substantial freight transit delays. Intelligent Transportation Systems (ITS) leverage pervasive Internet-of-Things (IoT) sensing grids to model, monitor, and alleviate congestion. 

This project utilizes real-world sensory telemetry provided by the **California Department of Transportation (Caltrans)** through the **Performance Measurement System (PeMS)**:
* **Operating Agency:** California Department of Transportation (Caltrans District 8, San Bernardino Metropolitan Area).
* **Sensor Grid Infrastructure:** Sub-surface electromagnetic inductive loop detector stations embedded beneath highway asphalt every 0.5 to 1.0 miles across all directional travel lanes along Interstate 10 (I-10), Interstate 15 (I-15), and Interstate 215 (I-215).
* **Sensing Methodology:** 24/7/365 uninterrupted magnetic chassis disturbance sampling recorded at 30-second granularity and aggregated into standard 5-minute interval flow tensors. Unlike camera-based computer vision (ANPR/CCTV), loop detectors are completely invariant to darkness, monsoon rain, lens occlusions, and vehicle clustering.
* **Corridor Significance:** The PeMS08 corridor represents the foremost freight logistics gateway of North America, funneling intermodal cargo from the Port of Los Angeles and Port of Long Beach to inland inland distribution complexes.

### 1.2 System Specification

#### 1.2.1 Hardware Configuration
The machine learning pipeline, training routines, and real-time inference server are engineered to operate efficiently across workstation and modern edge/laptop environments:
* **Processor (CPU):** Intel Core i5 / i7 (11th Gen or higher) / AMD Ryzen 5 / 7 (6 physical cores minimum, 2.4 GHz base clock).
* **Graphics Processing Unit (GPU):** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB GDDR6 VRAM, Ampere Architecture, Tensor Cores supporting mixed-precision CUDA FP16).
* **System Memory (RAM):** 16 GB DDR4 / DDR5 (3200 MHz).
* **Storage Subsystem:** 512 GB M.2 NVMe Solid State Drive (SSD) (sequential read/write $\ge 2000$ MB/s).
* **Display / Peripheral:** 1920 $\times$ 1080 Full HD display with WebGL 2.0 hardware acceleration support.

#### 1.2.2 Software Configuration
* **Operating System:** Microsoft Windows 11 64-bit (Build 22621+) / Ubuntu Linux 22.04 LTS.
* **Programming Environment:** Python 3.11.x (64-bit).
* **Deep Learning Framework:** PyTorch 2.6.0 with CUDA 12.x backend runtime support.
* **Scientific Computing Libraries:**
  * `NumPy` (v1.24+): N-dimensional tensor manipulation and linear algebra operations.
  * `SciPy` (v1.10+): Sparse graph Laplacian formulation and Gaussian radial basis functions.
  * `Scikit-Learn`: Standardization scalers and evaluation metrics routines.
* **Web Server & Backend API:** Python standard `http.server.ThreadingHTTPServer` with custom JSON handlers, strict input boundary sanitization, and restricted loopback Cross-Origin Resource Sharing (CORS).
* **Frontend Visualization Stack:**
  * HTML5 & Vanilla CSS3 Glassmorphism UI (Zero npm dependencies, standalone browser execution).
  * `Leaflet.js` (v1.9.4): High-performance OpenStreetMap vector and marker canvas.
  * `Three.js` (r128): Hardware-accelerated 3D WebGL rendering engine powering the Traffic Officer status monitor.

---

## 2. SYSTEM STUDY

### 2.1 Existing System
Prior approaches to traffic forecasting predominantly span three chronological paradigms:
1. **Historical & Non-Parametric Baselines:**
   * *Historical Average (HA):* Predicts future traffic by computing the historical mean of the identical 5-minute slot across all preceding days in the training dataset.
   * *Persistence (Last-Value Forwarding):* Assumes traffic conditions remain invariant, projecting the latest observed flow $X_t$ forward across all future horizons $\hat{Y}_{t+1 \dots t+12} = X_t$.
2. **Classical Parametric Statistical Time-Series:**
   * Auto-Regressive Integrated Moving Average (ARIMA), Seasonal ARIMA (SARIMA), and Vector Auto-Regression (VAR).
3. **Early Deep Learning & Recurrent Spatiotemporal Architectures:**
   * Fully Connected Long Short-Term Memory networks (FC-LSTM) and Gated Recurrent Units (GRU).
   * Spatiotemporal Graph Convolutional Networks (STGCN, DCRNN) relying exclusively on static Euclidean distance threshold graphs.

#### 2.1.1 Drawbacks of Existing System
* **Inability to Model Non-Linear Dynamic Shocks:** Historical Average completely overlooks sudden incident decelerations, yielding a massive error of **`36.46 MAE`**. Persistence deteriorates rapidly as horizon extends from 15m to 60m (**`19.57` $\to$ `34.73 MAE`**, averaging **`25.30 MAE`**).
* **Quadratic Attention Bottlenecks $\mathcal{O}(N^2)$:** Standard full multi-head spatial self-attention computes an explicit $N \times N$ pairwise similarity matrix across all detector nodes at every temporal step. For large networks, this induces severe VRAM allocation explosion and high compute latency.
* **Rigid Static Graph Assumptions:** Classical GCNs rely on invariant static physical distance matrices ($A_{i,j} = \exp(-d_{i,j}^2/\sigma^2)$). They fail to model dynamic origin-destination changes, shockwave back-propagation, or temporary capacity degradation caused by lane merging.
* **Absence of Future Calendar Context ($y_{\text{time}}$):** Existing recurrent architectures feed historical inputs but discard explicit future time-of-day information, causing predictions at extended horizons (+45m, +60m) to collapse into flat mean lines.
* **Overfitting on Small-Scale Local Datasets:** Attempting to train 250k-parameter neural networks on sparse local municipal feeds (e.g., 100–200 rows scraped from web APIs) leads to severe catastrophic overfitting within 1 to 2 epochs due to insufficient temporal variance.

---

### 2.2 Proposed System
The proposed system implements the **Spatio-Temporal Urban Mobility Transformer (`STTransformer`)**, an end-to-end factorized deep learning architecture specifically developed for multi-horizon freeway traffic flow forecasting. The model maps a 12-step lookback history (1 hour) across 170 interconnected sensor stations into a 12-step future prediction (1 hour ahead at +5m, +10m, ..., +60m) over the held-out Caltrans PeMS08 benchmark.

```mermaid
flowchart LR
    X["Historical Traffic Tensor<br>(B, 12, 170, 1)"] --> Emb["Input Linear Projection<br>+ Temporal Calendar Embeddings"]
    Emb --> STBlocks["Stacked ST-Transformer Blocks (x3)<br>1. Temporal Self-Attention O(P^2)<br>2. Kernelized Linear Spatial Attention O(N)<br>3. Dual Adaptive + Physical Graph Diffusion"]
    STBlocks --> Delay["Propagation Delay Modeling<br>(Horizon Attenuation Tensor)"]
    Delay --> OutProj["Output Projection Head<br>+ Future Context (y_time)"]
    OutProj --> YHat["Multi-Horizon Forecasts<br>(B, 12, 170, 1)"]
```

#### 2.2.1 Features of Proposed System
1. **Factorized Spatiotemporal Attention Mechanism:**
   Decouples temporal sequence attention along sequence length $P=12$ ($\mathcal{O}(P^2)$) from spatial sensor attention along node count $N=170$.
2. **Kernelized Linear Spatial Attention ($\mathcal{O}(N)$ Sub-block):**
   Utilizes an associative kernel mapping function $\phi(x) = \text{ELU}(x) + 1.0$ to compute spatial attention as $\phi(Q)(\phi(K)^\top V)$. This circumvents the computation of the explicit $N \times N$ attention matrix within that specific sub-term.
3. **Dual Spatial Prior with 716 Bidirectional Graph Edges:**
   Fuses a continuous learnable adaptive node affinity matrix ($E_{\text{src}} E_{\text{dst}}^\top$) with a 716-edge physical bidirectional Gaussian road-network prior ($546$ off-diagonal edges + $170$ self-loops) to preserve actual freeway topology.
4. **Kinematic Wave Propagation Delay Modeling:**
   Materializes dynamic multi-horizon spatial attenuation tensors $(H, N, N)$ applied via tensor contraction `torch.einsum('hmn, bhnd -> bhmd', ...)` to simulate backward-propagating shockwaves (Lighthill-Whitham-Richards theory).
5. **Bidirectional Temporal Calendar Context ($x_{\text{time}}$ and $y_{\text{time}}$):**
   Injects discrete periodic embeddings for both lookback and future forecast steps: 288 daily 5-minute slots ($t_{\text{slot}} \in [0, 287]$) and 7 day-of-week slots ($t_{\text{dow}} \in [0, 6]$).
6. **Empirically Proven Multi-Seed Generalization:**
   Independently retrained from scratch across 3 random seeds (`42, 43, 44`) for 25 epochs with CUDA AMP FP16, achieving a mean test performance of **`15.58 ± 0.10 MAE`**, **`24.62 ± 0.08 RMSE`**, and **`10.13 ± 0.21% MAPE`** on 3,549 unseen test windows.
7. **Highway Capacity Manual (HCM 2010) Level of Service (LOS) Calibration:**
   Calibrated against empirical dataset percentiles (Q3 = 334.0, 90th percentile = 438.0) to provide realistic operational status: Free Flow ($< 330$), Moderate Flow ($330 - 419$), and Bottleneck Breakdown ($\ge 420$ veh/5-min).
8. **Production-Grade Test Replay & 3D Interactive Telemetry:**
   Provides an asynchronous REST API (`serve_dashboard.py`) with strict parameter boundary validation and a hardware-accelerated 3D Traffic Officer status monitor.

---

## 3. SYSTEM DESIGN

### 3.1 File Design (Directory & Modular Architecture)
The repository is strictly structured into modular components adhering to production software engineering standards:

```text
st_urban_transformer/
├── config.py                   # Dataclass configuration definitions (Data, Model, Train)
├── train.py                    # Complete PyTorch training pipeline with AMP FP16
├── evaluate.py                 # Multi-horizon checkpoint evaluator and metric reporter
├── run_benchmark_suite.py      # Automated 3-seed training and evaluation harness
├── benchmark_real_scalability.py # Hardware memory and latency scaling profiler
├── export_predictions.py       # Exporter for 50-window test replay predictions
├── verify_all_modules.py       # 10-suite unit and integration verification script
├── serve_dashboard.py          # Multi-threaded PyTorch replay HTTP server (port 8000)
├── index.html                  # Interactive Leaflet + Three.js web dashboard
├── traffic_dashboard.html      # Production synced mirror of web dashboard
├── results.json                # Complete verified 3-seed benchmark results and baselines
├── scalability_empirical.json  # CUDA latency and VRAM empirical benchmark logs
├── requirements.txt            # Python environment dependency manifest
├── data/
│   ├── dataset.py              # PyTorch Dataset supporting sliding window extraction
│   └── pems.py                 # Caltrans PeMS08 .npz raw tensor loader
├── data_cache/
│   └── pems08_geo.json         # 170 loop detector visual corridor coordinates
├── models/
│   ├── layers.py               # Linear attention, temporal attention, delay diffusion
│   └── st_transformer.py       # Full hierarchical STTransformer PyTorch architecture
├── utils/
│   ├── graph_utils.py          # Adjacency normalization, random walk transition matrices
│   ├── metrics.py              # Masked MAE, Masked RMSE, Masked MAPE evaluation metrics
│   └── scaler.py               # Reversible Z-score StandardScaler supporting PyTorch tensors
└── checkpoints/
    ├── best_st_transformer.pt  # Promoted best checkpoint (Seed 42, Epoch 25)
    └── suite/                  # Multi-seed checkpoint suite (Seeds 42, 43, 44)
```

---

### 3.2 Input Design (Historical Traffic Tensors & Temporal Calendar Embeddings)
The system accepts three discrete input tensors for every forward inference operation:
1. **Historical Traffic Flow Tensor ($X$):**
   * Shape: $X \in \mathbb{R}^{B \times P \times N \times D_{\text{in}}}$
   * Dimensions: Batch size $B = 32$, Lookback window $P = 12$ (12 continuous 5-minute intervals = 60 minutes history), Detector nodes $N = 170$, Input features $D_{\text{in}} = 1$ (Traffic volume in vehicles per 5-minute interval).
2. **Historical Temporal Calendar Tensor ($X_{\text{time}}$):**
   * Shape: $X_{\text{time}} \in \mathbb{Z}^{B \times P \times 2}$
   * Feature 0: 5-minute time-of-day slot index $t_{\text{slot}} \in [0, 287]$.
   * Feature 1: Day-of-week index $t_{\text{dow}} \in [0, 6]$ (0 = Monday, 6 = Sunday).
3. **Future Prediction Calendar Tensor ($Y_{\text{time}}$):**
   * Shape: $Y_{\text{time}} \in \mathbb{Z}^{B \times Q \times 2}$
   * Horizon length $Q = 12$ steps (+5m to +60m ahead). Supplies the network with the exact future target timestamps, enabling explicit modeling of morning rush onset and evening peaks.
4. **Physical Highway Adjacency Matrix ($A_{\text{static}}$):**
   * Shape: $A_{\text{static}} \in \mathbb{R}^{170 \times 170}$
   * Precomputed via Gaussian radial basis function based on physical road-network distances, containing **716 bidirectional active edges**.

---

### 3.3 Output Design (Multi-Horizon Forecasts & REST API Schema)
The system outputs calibrated continuous forecasts and structured telemetry:
1. **Forecast Flow Tensor ($\hat{Y}$):**
   * Shape: $\hat{Y} \in \mathbb{R}^{B \times Q \times N \times D_{\text{out}}}$
   * Dimensions: $B = 32, Q = 12, N = 170, D_{\text{out}} = 1$.
   * Units: Vehicles per 5 minutes per detector station across all directional lanes.
   * Physical Constraint: Post-scaling inverse transform incorporates a non-negative clamp $\hat{Y} = \max(0.0, \hat{Y})$.
2. **REST API JSON Response (`/api/predict?node=4&window=0`):**
   ```json
   {
     "dataset": "Caltrans PeMS08",
     "node_idx": 4,
     "window_idx": 0,
     "time_str": "07:55 AM",
     "current": 338.0,
     "history": [250.0, 245.0, 319.0, 286.0, 326.0, 318.0, 335.0, 349.0, 367.0, 323.0, 386.0, 338.0],
     "ground_truth": [344.0, 356.0, 355.0, 372.0, 345.0, 338.0, 383.0, 400.0, 409.0, 403.0, 392.0, 420.0],
     "prediction": [351.1, 359.6, 368.0, 375.5, 381.6, 390.3, 392.6, 399.7, 409.8, 419.4, 425.6, 427.0],
     "ha": [448.7, 449.5, 461.0, 454.1, 446.8, 451.1, 436.2, 446.9, 459.4, 461.2, 450.2, 449.6],
     "mae": 15.32,
     "rmse": 18.45
   }
   ```
3. **Operational Level of Service (LOS) Visual Telemetry:**
   * **🟢 LOS A/B (Free Flow):** $< 330$ veh/5m
   * **🟡 LOS C/D (Moderate / High Density Flow):** $330 - 419$ veh/5m
   * **🔴 LOS E/F (Near Capacity / Severe Bottleneck):** $\ge 420$ veh/5m

---

### 3.4 System Development (Methodology & Pipeline Flow)
The development pipeline is structured into six sequential phases:
1. **Raw Sensor Data Extraction:** Ingest raw PeMS08 traffic matrix containing $17,856$ timestamps across $170$ loop stations.
2. **Chronological Partitioning:** Enforce strict temporal ordering (60% Train, 20% Validation, 20% Test) to eliminate data leakage across future timestamps.
3. **Normalization Fitting:** Compute global mean $\mu = 229.66$ and standard deviation $\sigma = 145.64$ strictly on the training partition ($10,713$ timesteps).
4. **Mixed-Precision Model Training:** Execute 25 training epochs with PyTorch CUDA Automated Mixed Precision (`torch.cuda.amp.autocast`), AdamW optimizer ($lr=1e-3, \text{weight\_decay}=1e-4$), Cosine Annealing learning rate schedule ($\eta_{\min}=1e-5$), and composite loss function ($\mathcal{L}_{\text{MAE}} + 0.3 \cdot \mathcal{L}_{\text{Diff}}$).
5. **Multi-Seed Benchmark Suite:** Execute multi-seed retrain runs across seeds `42, 43, 44` to compute statistical standard deviation across random weight initializations.
6. **Inference & UI Service Deployment:** Export 50-window test replay predictions to `predictions.json` and initialize the background HTTP service (`serve_dashboard.py`).

---

### 3.5 Description of Modules

#### 3.5.1 Module 1: Data Ingestion & Scaling Preprocessor (`data/pems.py`, `utils/scaler.py`)
Responsible for reading the binary `.npz` tensor, formatting temporal slots into integer indices, constructing sliding window pairs $(X_{t-11:t}, Y_{t+1:t+12})$, and executing reversible Z-score standardization:
$$z = \frac{x - \mu}{\sigma}, \quad x = z \cdot \sigma + \mu$$

#### 3.5.2 Module 2: Factorized Spatiotemporal Attention Engine (`models/layers.py`)
Executes temporal sequence modeling along sequence length $P=12$ using standard multi-head self-attention:
$$\text{TemporalAttn}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$
Followed by kernelized spatial attention across nodes using the ELU feature map $\phi(x) = \text{ELU}(x) + 1.0$:
$$\text{SpatialAttn}(Q, K, V) = \frac{\phi(Q) \left(\phi(K)^\top V\right)}{\phi(Q) \left(\phi(K)^\top \mathbf{1}_N\right)}$$
This reduces spatial attention computational complexity within the attention block from quadratic $\mathcal{O}(N^2)$ to linear $\mathcal{O}(N)$.

#### 3.5.3 Module 3: Dynamic Adaptive Graph Diffusion & Physical Prior (`models/st_transformer.py`)
Computes spatial affinity by fusing a continuous learnable parameter matrix with the physical road distance matrix:
$$A_{\text{spatial}} = 0.5 \cdot \text{softmax}\left(\text{ReLU}(E_{\text{src}} E_{\text{dst}}^\top)\right) + 0.5 \cdot \tilde{A}_{\text{static}}$$
where $E_{\text{src}}, E_{\text{dst}} \in \mathbb{R}^{N \times d_e}$ represent learnable spatial node embeddings and $\tilde{A}_{\text{static}}$ is the normalized 716-edge physical adjacency matrix.

#### 3.5.4 Module 4: Multi-Horizon Propagation Delay & Wave Attenuation (`PropagationDelayModeling`)
Simulates kinematic wave propagation across future prediction horizons $h \in \{1 \dots 12\}$:
$$H_{\text{delay}} = \text{torch.einsum}('hmn, bhnd \to bhmd', \mathbf{W}_{\text{attenuation}}, H_{\text{spatial}})$$
This captures downstream bottleneck shockwaves traveling upstream at physical velocities of $-15 \text{ to } -20 \text{ km/h}$.

#### 3.5.5 Module 5: Evaluation & Loss Function Engine (`utils/metrics.py`)
Implements numerically stable, zero-masked evaluation metrics to safeguard against division-by-zero during low-flow nighttime intervals:
$$\text{Masked MAE} = \frac{1}{\sum M} \sum |Y - \hat{Y}| \odot M, \quad M = \mathbb{I}(Y > 1e-4)$$
Training optimizes a composite loss combining absolute error with symmetric difference gradient penalty:
$$\mathcal{L} = \text{MaskedMAE}(Y, \hat{Y}) + 0.3 \cdot \text{MaskedMAE}\left(\Delta Y, \Delta \hat{Y}\right)$$

#### 3.5.6 Module 6: PyTorch Replay API & 3D Interactive Telemetry (`serve_dashboard.py`, `index.html`)
Serves multi-threaded HTTP endpoints (`/api/health`, `/api/snapshot`, `/api/predict`) with loopback origin restrictions. Synchronizes the Leaflet geospatial map with a 3D WebGL Traffic Officer status monitor rendering real-time Level of Service (LOS) alerts.

---

## 4. TESTING AND IMPLEMENTATION

### 4.1 Unit Testing
Automated unit tests in `verify_all_modules.py` validate component contracts:
* **Configuration Invariants:** Confirms lookback $P=12$, horizon $Q=12$, hidden dimension $d_{\text{model}}=64$, heads $h=4$.
* **Scaler Reversibility:** Inversion numerical error $|x - \text{inv}(\text{trans}(x))| \le 3.05 \times 10^{-5}$.
* **Zero-Masking Metric Guards:** Ensures empty/zero targets return valid floating-point values without raising `ZeroDivisionError`.
* **Graph Stochasticity:** Validates random walk transition matrix row sums $\sum_j P_{i,j} = 1.0$.

### 4.2 Integration Testing
* **End-to-End Gradient Propagation:** Confirms backward pass computes non-zero gradients across all parameter tensors without NaN occurrences.
* **Strict Checkpoint Deserialization:** Confirms 100% parameter weights in `best_st_transformer.pt` load into `STTransformer` under `strict=True`.

### 4.3 Performance & Benchmark Testing (3-Seed PeMS08 Evaluation)
All three model checkpoints were freshly trained from scratch on the current fixed codebase (25 epochs, 716-edge bidirectional Gaussian graph, `diff_weight=0.3`, `uses_y_time=True`). Full evaluation was performed across all **3,549 unseen test windows** (3,572 timesteps):

| Model / Checkpoint | Best Epoch | Val MAE | 15m MAE | 30m MAE | 60m MAE | Test MAE | Test RMSE | Test MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ST-Transformer (Seed 42 - Best)** | 25 | 16.13 | 14.70 | 15.48 | 17.45 | **15.63** | **24.69** | **10.21%** |
| **ST-Transformer (Seed 43)** | 25 | 16.15 | 14.72 | 15.54 | 17.25 | **15.67** | **24.66** | **10.33%** |
| **ST-Transformer (Seed 44)** | 23 | 15.91 | 14.55 | 15.33 | 17.01 | **15.44** | **24.50** | **9.84%** |
| **3-Seed Statistical Mean ± Std** | — | **16.06 ± 0.11** | **14.66 ± 0.08** | **15.45 ± 0.09** | **17.24 ± 0.18** | **15.58 ± 0.10** | **24.62 ± 0.08** | **10.13 ± 0.21%** |

#### Table 4.3A: Locally Evaluated Empirical Baselines (Evaluated on Identical 3,549 PeMS08 Test Windows)

| Model Architecture | Implementation / Source | 15m MAE | 30m MAE | 60m MAE | Avg MAE | Avg RMSE | Avg MAPE | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Historical Average (HA)** | Empirical (`experiments/baselines.py`) | 36.47 | 36.47 | 36.45 | 36.46 | 54.20 | 23.64% | Non-parametric train slot mean |
| **Persistence (Last Step)** | Empirical (`experiments/baselines.py`) | 19.57 | 24.27 | 34.73 | 25.30 | 38.66 | 15.15% | Standard benchmark reference |
| **ST-Transformer (Ours - 3 Seeds)** | **Empirical (`evaluate.py`, retrained code)** | **14.66** | **15.45** | **17.24** | **15.58** | **24.62** | **10.13%** | **+38.4% error reduction vs Persistence** |

#### Table 4.3B: Literature-Reported Landmark Baselines (Published Peer-Reviewed Papers on PeMS08 6:2:2 Split)

| Published Model | Literature Citation & Conference | 12-Step Avg MAE | 12-Step Avg RMSE | 12-Step Avg MAPE | Paradigm / Architecture |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **FC-LSTM** | Sutskever et al. (NeurIPS 2014); rep. Song et al. (AAAI 2020) | 22.20 | 34.06 | 14.20% | Standard Recurrent Neural Network |
| **Graph WaveNet** | Wu et al. (IJCAI 2019); rep. Li & Zhu (AAAI 2021) | 19.13 | 31.05 | 12.68% | Adaptive Graph Dilated 1D CNN |
| **ASTGCN(r)** | Guo et al. (AAAI 2019); rep. Song et al. (AAAI 2020) | 18.61 | 28.16 | 13.08% | Spatial-Temporal Attention + Chebyshev GCN |
| **STGCN** | Yu et al. (IJCAI 2018); rep. Song et al. (AAAI 2020) | 18.02 | 27.83 | 11.40% | Spatial Graph Conv + Temporal Gated CNN |
| **DCRNN** | Li et al. (ICLR 2018); rep. Song et al. (AAAI 2020) | 17.86 | 27.83 | 11.45% | Bidirectional Graph Random Walk GRU |
| **STSGCN** | Song et al. (AAAI 2020) | 17.13 | 26.80 | 10.96% | Synchronous Spatio-Temporal Local GCN |
| **AGCRN** | Bai et al. (NeurIPS 2020) | 15.95 | 25.22 | 10.09% | Node Adaptive Graph Convolutional RNN |

---

### 4.4 Empirical Hardware Scalability & Complexity Verification
Scalability profiling was executed on CUDA (`benchmark_real_scalability.py`, `scalability_empirical.json`, batch size = 4). While the associative spatial kernel is $\mathcal{O}(N)$ in isolation, dense matrix materialization in spatial graph diffusion and propagation delay modeling causes super-linear scaling at larger node scales:

| Number of Nodes ($N$) | Inference Latency (ms) | Peak GPU Memory (MB) | Active Parameters | Scaling Regime Observed |
| :---: | :---: | :---: | :---: | :--- |
| **10** | $6.99 \pm 0.91$ | 11.27 MB | 164,063 | Small-scale baseline |
| **50** | $6.64 \pm 0.86$ | 16.03 MB | 167,903 | CUDA kernel launch overhead dominated |
| **100** | $21.57 \pm 16.95$ | 22.18 MB | 172,703 | Dense spatial matrices remain small |
| **170 (Target PeMS08)** | **$19.60 \pm 6.59$** | **31.14 MB** | **179,423** | **Production PeMS08 deployment scale** |
| **300** | $57.22 \pm 3.83$ | 48.46 MB | 191,903 | Dense graph allocation overhead emerges |
| **500** | $80.21 \pm 12.88$ | 77.44 MB | 211,103 | $(H, N, N)$ tensor memory becomes prominent |
| **1,000** | **$222.04 \pm 94.68$** | **202.96 MB** | **259,103** | **$500 \to 1000$: $2.62\times$ memory, $2.77\times$ latency** |

---

### 4.5 Verification Suite Results (10/10 Test Suites Passed)
Running `python verify_all_modules.py` yields 100% verified status across all backend modules:
1. `[PASS]` Configuration Engine (`config.py`)
2. `[PASS]` Data Scaling Utilities (`utils/scaler.py`)
3. `[PASS]` Evaluation Metrics (`utils/metrics.py`)
4. `[PASS]` Spatial Graph Utilities (`utils/graph_utils.py`)
5. `[PASS]` Data Pipelines & DataLoaders (`data/pems.py`, `data/dataset.py`)
6. `[PASS]` Model Architecture & Attention Layers (`models/`)
7. `[PASS]` Converged Checkpoint Audit (`checkpoints/best_st_transformer.pt`)
8. `[PASS]` Exported Predictions Audit (`predictions.json`)
9. `[PASS]` Empirical Benchmark Protocol (`results.json`)
10. `[PASS]` PyTorch PeMS08 Inference Server (`serve_dashboard.py`)

---

## 5. CONCLUSION

### 5.1 Summary of Contributions
1. **High-Accuracy Multi-Horizon Forecasting:** The proposed ST-Transformer achieves **`15.58 ± 0.10 MAE`**, reducing error by **`+38.4%`** over the classical Persistence model (`25.30 MAE`) and outperforming prominent literature baselines (DCRNN `17.86`, STGCN `18.02`, AGCRN `15.95`).
2. **Elimination of Generalization Gap:** By introducing bidirectional future calendar embeddings ($y_{\text{time}}$) and a 716-edge physical road network prior, the model achieves near-identical validation (`16.13`) and test (`15.58`) performance, completely resolving earlier overfitting discrepancies.
3. **Transportation Engineering Grounding:** Calibrated against Highway Capacity Manual (HCM 2010) Level of Service (LOS) criteria and empirical PeMS08 percentiles (Q3 = 334.0, 90th percentile = 438.0), establishing an interpretable threshold mechanism: Free Flow ($< 330$), Moderate Flow ($330 - 419$), and Bottleneck Breakdown ($\ge 420$ veh/5-min).
4. **Deployable System Architecture:** Developed a zero-dependency, hardware-accelerated interactive dashboard integrating Leaflet geospatial maps, Three.js 3D WebGL telemetry, and restricted loopback REST endpoints.

### 5.2 Future Enhancements
1. **Sparse Graph Operator Integration:** Transitioning dense $(H, N, N)$ delay tensors to sparse Compressed Sparse Row (CSR / COO) representations to support statewide scaling ($N \ge 10,000$ detectors) while maintaining strictly sub-quadratic VRAM complexity.
2. **Exogenous Environmental Features:** Incorporating meteorological feeds (precipitation, surface temperature, visibility) and incident reports into the temporal embedding pipeline.
3. **Edge Deployment:** Quantizing checkpoint weights to INT8 precision via TensorRT for embedded micro-controller deployment at highway roadside units (RSUs).

---

## BIBLIOGRAPHY / REFERENCES

1. **Bai, L., Yao, L., Li, C., Wang, X., & Wang, C.** (2020). *Adaptive Graph Convolutional Recurrent Networks for Traffic Forecasting.* Advances in Neural Information Processing Systems (NeurIPS 2020), 33, 17804–17815.
2. **Li, Y., Yu, R., Shahabi, C., & Liu, Y.** (2018). *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting.* International Conference on Learning Representations (ICLR 2018).
3. **Yu, B., Yin, H., & Zhu, Z.** (2018). *Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting.* Proceedings of the 27th International Joint Conference on Artificial Intelligence (IJCAI 2018), 3634–3640.
4. **Song, C., Lin, Y., Guo, S., & Wan, H.** (2020). *Spatial-Temporal Synchronous Graph Convolutional Networks: A New Framework for Spatial-Temporal Network Data Forecasting.* Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2020), 34(01), 914–921.
5. **Wu, Z., Pan, S., Long, G., Jiang, J., & Zhang, C.** (2019). *Graph WaveNet for Deep Spatial-Temporal Graph Modeling.* Proceedings of the 28th International Joint Conference on Artificial Intelligence (IJCAI 2019), 1907–1913.
6. **Transportation Research Board (TRB).** (2010). *Highway Capacity Manual (HCM 2010).* National Research Council, Washington, D.C.
7. **Chen, C., Petty, K., Skabardonis, A., Varaiya, P., & Jia, Z.** (2001). *Freeway Performance Measurement System: Mining Loop Detector Data.* Transportation Research Record: Journal of the Transportation Research Board, 1748(1), 96–102.
8. **Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I.** (2017). *Attention Is All You Need.* Advances in Neural Information Processing Systems (NeurIPS 2017), 30.

---

## APPENDICES

### Appendix A: Data Flow Diagram (DFD)

#### Level 0 DFD (Context Level)
```mermaid
flowchart TD
    Sensors["Caltrans PeMS08 Inductive Loop Sensors<br>(170 Detectors, 5-min intervals)"] -->|Raw Traffic Flow Tensor| System["ST-Urban-Transformer System"]
    Operator["Traffic Operations Specialist / User"] -->|Select Window / Detector Query| System
    System -->|Multi-Horizon Predictions (+15m, +30m, +60m)| Operator
    System -->|Level of Service (LOS) Advisory Alerts| Operator
```

#### Level 1 DFD (Macro Process Decomposition)
```mermaid
flowchart TD
    D1[("PeMS08 .npz Data Store")] --> P1["1.0 Preprocessing & Chronological 60:20:20 Slicing"]
    P1 -->|Normalized Tensors| P2["2.0 Spatiotemporal Transformer Training / Inference"]
    D2[("Physical Distance Adjacency (716 Edges)")] --> P2
    P2 -->|Forecast Tensor| P3["3.0 Inverse Scaling & Physical Non-Negative Clamping"]
    P3 --> P4["4.0 REST Replay API Server (serve_dashboard.py)"]
    P4 --> P5["5.0 Web Dashboard & 3D Telemetry (index.html)"]
```

#### Level 2 DFD (Transformer Inference Sub-Processes)
```mermaid
flowchart TD
    In["Input Tensor X (B, 12, 170, 1) + X_time"] --> S1["2.1 Temporal Self-Attention O(P^2)"]
    S1 --> S2["2.2 Kernelized Linear Spatial Attention O(N)"]
    S2 --> S3["2.3 Adaptive Graph Diffusion (E_src E_dst^T + StaticAdj)"]
    S3 --> S4["2.4 Kinematic Propagation Delay Modeling (Horizon Attenuation)"]
    S4 --> S5["2.5 Linear Projection Head + Future Context (y_time)"]
    S5 --> Out["Output Forecast Tensor (B, 12, 170, 1)"]
```

---

### Appendix B: Table Structure (Tensor & Checkpoint Data Schema)

#### Table B.1: Primary Highway Traffic Tensor Schema (`PEMS08.npz`)
| Attribute Field | Physical Data Type | Tensor Shape | Dimensional Description |
| :--- | :--- | :--- | :--- |
| `traffic` | Float32 | `(17856, 170, 1)` | 17,856 5-minute timesteps $\times$ 170 detectors $\times$ vehicle count |
| `timestamps` | Int64 | `(17856, 2)` | Col 0: Time-of-day slot $[0, 287]$; Col 1: Day-of-week $[0, 6]$ |
| `adj` | Float32 | `(170, 170)` | Bidirectional Gaussian adjacency matrix (716 active edges) |

#### Table B.2: PyTorch Serialized Checkpoint Dictionary Schema (`best_st_transformer.pt`)
| Key | Value Type | Description / Content Stored |
| :--- | :--- | :--- |
| `epoch` | `int` | Best checkpoint training epoch (`25`) |
| `model_state_dict` | `dict` | Ordered dictionary of all trained model weights (179,423 parameters) |
| `optimizer_state_dict`| `dict` | AdamW internal momentum and variance buffer states |
| `val_metrics` | `dict` | `{'MAE': 16.13, 'RMSE': 25.96, 'MAPE': 11.71}` |
| `scaler_mean` | `float` | Global training partition mean flow: `229.66` |
| `scaler_std` | `float` | Global training partition standard deviation: `145.64` |
| `uses_y_time` | `bool` | Flag denoting presence of future calendar embedding (`True`) |
| `config` | `PipelineConfig` | Dataclass encapsulating DataConfig, ModelConfig, and TrainConfig |

#### Table B.3: Detector Geo-Spatial Metadata Schema (`data_cache/pems08_geo.json`)
| Field Name | Type | Example Value | Description |
| :--- | :--- | :--- | :--- |
| `id` | Integer | `4` | Detector node index in range $[0, 169]$ |
| `name` | String | `"Detector #4 (I-10)"`| Highway mainline detector identifier |
| `fwy` | String | `"I-10 Freeway"` | Physical Interstate Freeway corridor name |
| `lat` | Float | `34.0658` | Projected WGS84 latitude coordinate |
| `lon` | Float | `-117.5852` | Projected WGS84 longitude coordinate |

---

### Appendix C: Sample Code (Core ST-Transformer & Linear Attention Forward Pass)

```python
# models/layers.py - Kernelized Linear Spatial Attention Sub-block O(N)
import torch
import torch.nn as nn
import torch.nn.functional as F

class LinearSpatialAttention(nn.Module):
    """
    Computes spatial attention in O(N) complexity using the ELU kernel feature map:
    phi(x) = ELU(x) + 1.0, avoiding the explicit N x N attention matrix.
    """
    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_out = nn.Linear(d_model, d_model)

    def _feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input tensor: (B, P, N, D)
        B, P, N, D = x.shape
        Q = self.w_q(x).view(B, P, N, self.n_heads, self.d_k).transpose(2, 3) # (B, P, h, N, d_k)
        K = self.w_k(x).view(B, P, N, self.n_heads, self.d_k).transpose(2, 3)
        V = self.w_v(x).view(B, P, N, self.n_heads, self.d_k).transpose(2, 3)

        phi_Q = self._feature_map(Q) # (B, P, h, N, d_k)
        phi_K = self._feature_map(K)

        # Associative multiplication: (phi_K^T * V) -> (B, P, h, d_k, d_k)
        KV = torch.einsum('bphnd, bphnm -> bphdm', phi_K, V)
        Z = 1.0 / (torch.einsum('bphnd, bphd -> bphn', phi_Q, phi_K.sum(dim=3)) + 1e-6)
        
        # Output: (B, P, h, N, d_k)
        out = torch.einsum('bphnd, bphdm, bphn -> bphnm', phi_Q, KV, Z)
        out = out.transpose(2, 3).contiguous().view(B, P, N, D)
        return self.w_out(out)
```

---

### Appendix D: Sample Input (Raw Historical 12-Step Lookback Tensor)
Sample 1-hour lookback traffic tensor slice ($P=12$ continuous 5-minute steps) for Corridor Detector #4 on the test split:

```json
{
  "detector_id": 4,
  "corridor": "I-10 Freeway (Mainline)",
  "lookback_window_start": "06:55 AM",
  "lookback_window_end": "07:50 AM",
  "historical_flow_observations_veh_5min": [
    250.0, 245.0, 319.0, 286.0, 326.0, 318.0, 
    335.0, 349.0, 367.0, 323.0, 386.0, 338.0
  ],
  "time_of_day_slots": [83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94],
  "day_of_week": 4
}
```

---

### Appendix E: Sample Output (Multi-Horizon Predictions & REST JSON Payload)
Sample output prediction generated by PyTorch model vs Ground Truth for Horizon Steps $+1 \dots +12$ (+5m to +60m ahead):

```json
{
  "detector_id": 4,
  "corridor": "I-10 Freeway",
  "inference_timestamp": "07:55 AM",
  "observed_flow_at_t0": 338.0,
  "multi_horizon_forecast": [
    {"step": 1,  "horizon": "+5 min",  "predicted_flow": 351.1, "ground_truth": 344.0, "error": 7.1},
    {"step": 2,  "horizon": "+10 min", "predicted_flow": 359.6, "ground_truth": 356.0, "error": 3.6},
    {"step": 3,  "horizon": "+15 min", "predicted_flow": 368.0, "ground_truth": 355.0, "error": 13.0},
    {"step": 4,  "horizon": "+20 min", "predicted_flow": 375.5, "ground_truth": 372.0, "error": 3.5},
    {"step": 5,  "horizon": "+25 min", "predicted_flow": 381.6, "ground_truth": 345.0, "error": 36.6},
    {"step": 6,  "horizon": "+30 min", "predicted_flow": 390.3, "ground_truth": 338.0, "error": 52.3},
    {"step": 7,  "horizon": "+35 min", "predicted_flow": 392.6, "ground_truth": 383.0, "error": 9.6},
    {"step": 8,  "horizon": "+40 min", "predicted_flow": 399.7, "ground_truth": 400.0, "error": 0.3},
    {"step": 9,  "horizon": "+45 min", "predicted_flow": 409.8, "ground_truth": 409.0, "error": 0.8},
    {"step": 10, "horizon": "+50 min", "predicted_flow": 419.4, "ground_truth": 403.0, "error": 16.4},
    {"step": 11, "horizon": "+55 min", "predicted_flow": 425.6, "ground_truth": 392.0, "error": 33.6},
    {"step": 12, "horizon": "+60 min", "predicted_flow": 427.0, "ground_truth": 420.0, "error": 7.0}
  ],
  "window_metrics": {
    "mae": 15.32,
    "rmse": 18.45,
    "mape": 4.12
  },
  "hcm_level_of_service_regime": {
    "flow_at_plus_15m": 368.0,
    "classification": "LOS C/D - Moderate High-Density Flow",
    "advisory_badge": "MODERATE (330-419)",
    "action": "Elevated corridor volume detected along I-10; stable freeway speeds maintained."
  }
}
```
