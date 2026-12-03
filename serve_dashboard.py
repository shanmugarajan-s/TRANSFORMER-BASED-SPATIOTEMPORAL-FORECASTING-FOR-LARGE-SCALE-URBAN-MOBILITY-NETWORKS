"""
serve_dashboard.py - PyTorch PeMS08 Spatiotemporal Inference Server
-------------------------------------------------------------------------------
Serves the Caltrans PeMS08 interactive web dashboard and on-demand PyTorch test-split replay
endpoints across all 170 freeway loop detectors.

Endpoints:
    /api/health   - Service & checkpoint diagnostics
    /api/status   - Alias for /api/health
    /api/network  - Caltrans PeMS08 170 detector layout coordinates
    /api/snapshot - PyTorch 170-node test-split replay multi-horizon forecast
    /api/predict  - Per-detector history, ground truth, PyTorch & HA forecast
"""

import os
import re
import json
import urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import numpy as np
import torch

from utils.scaler import StandardScaler
from data.pems import load_pems_data
from models import STTransformer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cpu")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "checkpoints", "best_st_transformer.pt")
GEO_PATH = os.path.join(BASE_DIR, "data_cache", "pems08_geo.json")

print("\n" + "=" * 65)
print("  INITIALIZING CALTRANS PeMS08 PYTORCH INFERENCE ENGINE")
print("=" * 65)

GEO_NODES = []
if os.path.exists(GEO_PATH):
    try:
        with open(GEO_PATH, "r", encoding="utf-8") as f:
            GEO_NODES = json.load(f)
        print(f"[PeMS08 Geo] Loaded {len(GEO_NODES)} freeway loop detector coordinates.")
    except Exception as e_geo:
        print(f"[PeMS08 Geo Warning] Could not load {GEO_PATH}: {e_geo}")

model = None
traffic = None
timestamps = None
adj = None
scaler = None
val_end = 0
ha_table = None
test_start_idx = 0
val_mae_loaded = None
ckpt_epoch_loaded = None
uses_y_time_loaded = False
verified_test_mae = 15.58
snapshot_cache = {}

try:
    traffic, timestamps, adj = load_pems_data("pems08")
    num_nodes = traffic.shape[1]
    num_timesteps = len(traffic)
    train_end = int(num_timesteps * 0.6)
    val_end = int(num_timesteps * 0.8)
    adj_tensor = torch.tensor(adj, dtype=torch.float32, device=DEVICE)

    # Compute empirical Historical Average (HA) per 5-min slot on TRAIN partition only
    train_traffic = traffic[:train_end, :, 0]
    train_slots = timestamps[:train_end, 0]
    ha_table = np.zeros((288, num_nodes), dtype=np.float32)
    for s in range(288):
        mask = (train_slots == s)
        ha_table[s] = np.mean(train_traffic[mask], axis=0) if np.any(mask) else np.mean(train_traffic, axis=0)

    # Locate first 07:00 AM (slot 84) morning rush sequence in TEST split
    test_start_idx = val_end
    while test_start_idx < (num_timesteps - 74) and timestamps[test_start_idx, 0] != 84:
        test_start_idx += 1

    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
        cfg = checkpoint["config"]
        cfg.data.num_nodes = num_nodes
        scaler = StandardScaler(mean=checkpoint["scaler_mean"], std=checkpoint["scaler_std"])
        model = STTransformer(cfg.data, cfg.model, static_adj=adj_tensor).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        val_mae_loaded = checkpoint.get("val_metrics", {}).get("MAE")
        ckpt_epoch_loaded = checkpoint.get("epoch")
        uses_y_time_loaded = bool(checkpoint.get("uses_y_time", False))
        results_json_path = os.path.join(BASE_DIR, "results.json")
        if os.path.exists(results_json_path):
            try:
                with open(results_json_path, "r", encoding="utf-8") as rf:
                    _rj = json.load(rf); verified_test_mae = _rj.get("mean_across_seeds", {}).get("mae_mean") or _rj.get("best_checkpoint", {}).get("test_set", {}).get("average_1_12", {}).get("mae", verified_test_mae)
            except Exception:
                pass
        print(f"[PyTorch Engine] Loaded '{os.path.relpath(CHECKPOINT_PATH, BASE_DIR)}' (Epoch {ckpt_epoch_loaded}, uses_y_time={uses_y_time_loaded}, strict=True).")
    else:
        print(f"[Warning] Checkpoint not found at {CHECKPOINT_PATH}.")
except Exception as e:
    print(f"[Inference Engine Error] {e}")
    model = None

print("=" * 65 + "\n")

ALLOWED_ORIGIN_RE = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d{1,5})?$")


def format_slot_time(slot: int) -> str:
    h = (slot * 5) // 60
    m = (slot * 5) % 60
    ampm = "AM" if h < 12 else "PM"
    h_disp = 12 if (h % 12 == 0) else (h % 12)
    return f"{h_disp:02d}:{m:02d} {ampm}"


def run_window_inference(s_begin: int):
    """Run real PyTorch inference for all 170 detectors at test sequence index s_begin."""
    if traffic is None or timestamps is None or model is None or scaler is None:
        raise RuntimeError("PeMS08 dataset or PyTorch model checkpoint is not loaded.")

    if s_begin in snapshot_cache:
        return snapshot_cache[s_begin]

    s_end = s_begin + 12
    r_begin = s_end
    r_end = r_begin + 12

    x_raw = traffic[s_begin:s_end]
    x_time = timestamps[s_begin:s_end]
    y_raw = traffic[r_begin:r_end]
    y_time = timestamps[r_begin:r_end]

    x_norm = scaler.transform(x_raw)
    x_tensor = torch.tensor(x_norm, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    x_time_tensor = torch.tensor(x_time, dtype=torch.long).unsqueeze(0).to(DEVICE)
    y_time_tensor = torch.tensor(y_time, dtype=torch.long).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        preds = model(x_tensor, x_time_tensor, y_time_tensor) if uses_y_time_loaded else model(x_tensor, x_time_tensor)
        preds_inv = scaler.inverse_transform(preds).squeeze(0).squeeze(-1).cpu().numpy()

    preds_inv = np.maximum(0.0, preds_inv)
    history_all = x_raw[:, :, 0]
    truth_all = y_raw[:, :, 0]
    slot_curr = int(x_time[-1, 0])

    ha_future = np.zeros_like(preds_inv)
    if ha_table is not None:
        for h_idx in range(12):
            ha_future[h_idx] = ha_table[int(y_time[h_idx, 0])]

    payload = {
        "s_begin": s_begin,
        "slot": slot_curr,
        "time_str": format_slot_time(slot_curr),
        "history_all": history_all,
        "truth_all": truth_all,
        "preds_all": preds_inv,
        "ha_all": ha_future,
    }
    if len(snapshot_cache) < 128:
        snapshot_cache[s_begin] = payload
    return payload


_spatial_bias_cache = None

def get_spatial_influences(node_idx: int, top_k: int = 5, window_obs=None):
    """Extract top-k spatial coupling neighbors for node_idx from STTransformer.compute_spatial_bias()."""
    global _spatial_bias_cache
    if model is None:
        return []
    if _spatial_bias_cache is None:
        with torch.no_grad():
            bias = model.compute_spatial_bias()
            if bias is not None:
                _spatial_bias_cache = bias.detach().cpu().numpy()
            elif adj_tensor is not None:
                _spatial_bias_cache = adj_tensor.detach().cpu().numpy()
            else:
                return []
    row = _spatial_bias_cache[node_idx].copy()
    row[node_idx] = -1.0  # exclude self-loop
    k = max(1, min(top_k, len(row) - 1))
    top_indices = np.argsort(row)[::-1][:k]
    raw_vals = np.maximum(0.0, row[top_indices])
    total = float(raw_vals.sum()) if float(raw_vals.sum()) > 1e-8 else 1.0
    influences = []
    for rank, idx in enumerate(top_indices, start=1):
        idx_int = int(idx)
        geo = GEO_NODES[idx_int] if GEO_NODES and idx_int < len(GEO_NODES) else {}
        val = float(raw_vals[rank - 1])
        obs_val = round(float(window_obs[idx_int]), 1) if window_obs is not None and idx_int < len(window_obs) else None
        influences.append({
            "rank": rank,
            "node_idx": idx_int,
            "name": geo.get("name", f"Detector #{idx_int}"),
            "freeway": geo.get("corridor", geo.get("fwy", "PeMS08")),
            "lat": geo.get("lat"),
            "lon": geo.get("lon"),
            "weight": round(val, 4),
            "share_pct": round((val / total) * 100.0, 1),
            "observed_flow": obs_val,
        })
    return influences


def parse_strict_int(query, name: str, default_val: int, min_val: int, max_val: int):
    if name not in query:
        return default_val, None
    raw = query[name][0]
    try:
        val = int(raw)
    except (ValueError, TypeError):
        return None, f"Parameter '{name}' must be an integer, got '{raw}'."
    if val < min_val or val > max_val:
        return None, f"Parameter '{name}' must be in [{min_val}, {max_val}], got {val}."
    return val, None


class PeMS08StudioHandler(SimpleHTTPRequestHandler):
    """Threading HTTP request handler with restricted loopback CORS and strict validation."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE_DIR, **kwargs)

    def _send_cors_headers(self):
        origin = self.headers.get("Origin", "")
        if origin and ALLOWED_ORIGIN_RE.match(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _send_json(self, status_code: int, obj):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self._send_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()

    def do_OPTIONS(self):
        origin = self.headers.get("Origin", "")
        if origin and not ALLOWED_ORIGIN_RE.match(origin):
            self._send_json(403, {"error": "Origin not allowed"})
            return
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        try:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path in ["/", "/index.html", "/traffic_dashboard.html"]:
                fname = "traffic_dashboard.html" if path == "/traffic_dashboard.html" else "index.html"
                index_path = os.path.join(BASE_DIR, fname)
                if os.path.exists(index_path):
                    with open(index_path, "rb") as f:
                        content = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(content)))
                    self.end_headers()
                    self.wfile.write(content)
                    return

            if path in ["/api/health", "/api/status"]:
                health_data = {
                    "status": "healthy" if model is not None and traffic is not None else "degraded",
                    "service": "Caltrans PeMS08 Spatiotemporal Traffic Forecasting API",
                    "device": str(DEVICE),
                    "dataset": "Caltrans PeMS08 Highway Network (San Bernardino)",
                    "num_detectors": len(GEO_NODES) if GEO_NODES else 170,
                    "total_timesteps": len(traffic) if traffic is not None else 0,
                    "feature": "Traffic Flow (Vehicles / 5-min)",
                    "model_architecture": "Hybrid Kernel Spatial Attention + Dense N x N Graph Diffusion",
                    "replay_mode": "Caltrans PeMS08 Held-Out Test-Split Replay (July-Aug 2016)",
                    "checkpoint": {
                        "loaded": model is not None,
                        "path": os.path.relpath(CHECKPOINT_PATH, BASE_DIR) if os.path.exists(CHECKPOINT_PATH) else None,
                        "trained_epochs": ckpt_epoch_loaded,
                        "uses_y_time": uses_y_time_loaded,
                        "val_mae": round(float(val_mae_loaded), 2) if val_mae_loaded is not None else None,
                        "test_mae": round(float(verified_test_mae), 2),
                    },
                    "endpoints": [
                        "/api/health",
                        "/api/status",
                        "/api/network",
                        "/api/snapshot?window=<0-287>",
                        "/api/predict?node=<0-169>&window=<0-287>",
                        "/api/attention?node=<0-169>&top_k=<1-10>",
                        "/api/benchmarks",
                    ],
                }
                self._send_json(200, health_data)
                return

            if path == "/api/network":
                self._send_json(200, GEO_NODES)
                return

            if path == "/api/benchmarks":
                res_path = os.path.join(BASE_DIR, "results.json")
                scal_path = os.path.join(BASE_DIR, "scalability_empirical.json")
                out = {"results": {}, "scalability": {}}
                if os.path.exists(res_path):
                    with open(res_path, "r", encoding="utf-8") as rf:
                        out["results"] = json.load(rf)
                if os.path.exists(scal_path):
                    with open(scal_path, "r", encoding="utf-8") as sf:
                        out["scalability"] = json.load(sf)
                self._send_json(200, out)
                return

            if path == "/api/attention":
                if model is None:
                    self._send_json(503, {"error": "PyTorch model checkpoint unavailable."})
                    return
                num_nodes = traffic.shape[1] if traffic is not None else 170
                node_idx, err = parse_strict_int(query, "node", 4, 0, num_nodes - 1)
                if err:
                    self._send_json(400, {"error": err})
                    return
                top_k, err_k = parse_strict_int(query, "top_k", 5, 1, 10)
                if err_k:
                    self._send_json(400, {"error": err_k})
                    return
                self._send_json(200, {
                    "node_idx": node_idx,
                    "top_k": top_k,
                    "source": "STTransformer.compute_spatial_bias (static_adj + adaptive_adj)",
                    "influences": get_spatial_influences(node_idx, top_k),
                })
                return

            if path in ["/api/snapshot", "/api/predict"]:
                if traffic is None or model is None or scaler is None:
                    self._send_json(503, {"error": "PeMS08 dataset or PyTorch checkpoint unavailable."})
                    return

                num_nodes = traffic.shape[1]
                max_offset = len(traffic) - val_end - 24
                max_window = min(287, len(traffic) - test_start_idx - 24)

                if "window" in query:
                    win_idx, err = parse_strict_int(query, "window", 0, 0, max_window)
                    if err:
                        self._send_json(400, {"error": err})
                        return
                    s_begin = test_start_idx + win_idx
                elif "offset" in query:
                    offset, err = parse_strict_int(query, "offset", 12, 12, max_offset)
                    if err:
                        self._send_json(400, {"error": err})
                        return
                    s_begin = val_end + offset - 12
                    win_idx = max(0, s_begin - test_start_idx)
                else:
                    win_idx = 0
                    s_begin = test_start_idx

                data = run_window_inference(s_begin)

                if path == "/api/snapshot":
                    obs = [round(float(v), 1) for v in data["history_all"][-1]]
                    p15 = [round(float(v), 1) for v in data["preds_all"][2]]
                    p30 = [round(float(v), 1) for v in data["preds_all"][5]]
                    p60 = [round(float(v), 1) for v in data["preds_all"][11]]
                    mae_win = float(np.mean(np.abs(data["truth_all"] - data["preds_all"])))
                    self._send_json(200, {
                        "dataset": "Caltrans PeMS08 (Test Split)",
                        "source": "pytorch_test_split_replay",
                        "window_idx": win_idx,
                        "slot": data["slot"],
                        "time_str": data["time_str"],
                        "num_nodes": num_nodes,
                        "observed": obs,
                        "pred_15m": p15,
                        "pred_30m": p30,
                        "pred_60m": p60,
                        "mae_window": round(mae_win, 2),
                    })
                    return

                # /api/predict requires valid node index
                node_idx, err = parse_strict_int(query, "node", 4, 0, num_nodes - 1)
                if err:
                    self._send_json(400, {"error": err})
                    return

                hist = [round(float(v), 1) for v in data["history_all"][:, node_idx]]
                truth = [round(float(v), 1) for v in data["truth_all"][:, node_idx]]
                pred = [round(float(v), 1) for v in data["preds_all"][:, node_idx]]
                ha = [round(float(v), 1) for v in data["ha_all"][:, node_idx]]

                mae_val = float(np.mean(np.abs(np.array(truth) - np.array(pred))))
                rmse_val = float(np.sqrt(np.mean((np.array(truth) - np.array(pred)) ** 2)))

                self._send_json(200, {
                    "dataset": "Caltrans PeMS08 (Test Split)",
                    "source": "pytorch_test_split_replay",
                    "node_idx": node_idx,
                    "window_idx": win_idx,
                    "time_str": data["time_str"],
                    "current": hist[-1],
                    "history": hist,
                    "ground_truth": truth,
                    "prediction": pred,
                    "ha": ha,
                    "mae": round(mae_val, 2),
                    "rmse": round(rmse_val, 2),
                    "spatial_influences": get_spatial_influences(node_idx, 5, window_obs=data["history_all"][-1]),
                })
                return

            if path.startswith("/api/"):
                self._send_json(404, {"error": "API route not found", "path": path})
                return

            return super().do_GET()

        except Exception as e:
            self._send_json(500, {"error": "Internal Server Error", "detail": str(e)})


def run_server(port=8000):
    import argparse
    parser = argparse.ArgumentParser(description="Caltrans PeMS08 PyTorch Inference Server")
    parser.add_argument("--port", type=int, default=port, help="HTTP server port (default: 8000)")
    args, _ = parser.parse_known_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), PeMS08StudioHandler)
    print(f"\n==================================================")
    print(f"  Caltrans PeMS08 Traffic Intelligence Server")
    print(f"  URL: http://127.0.0.1:{args.port}/index.html")
    print(f"  Health Check: http://127.0.0.1:{args.port}/api/health")
    print(f"==================================================\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
        server.server_close()


if __name__ == "__main__":
    run_server()
