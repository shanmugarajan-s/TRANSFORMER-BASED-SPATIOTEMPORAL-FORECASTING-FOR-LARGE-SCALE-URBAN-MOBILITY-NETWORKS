"""Export full 24-hour (288-window) PyTorch PeMS08 test-split replay JSON for static GitHub Pages hosting."""
import os
import json
import torch
import numpy as np

from utils.scaler import StandardScaler
from data.pems import load_pems_data
from models import STTransformer


def format_slot_time(slot: int) -> str:
    h = (slot * 5) // 60
    m = (slot * 5) % 60
    ampm = "AM" if h < 12 else "PM"
    h_disp = 12 if (h % 12 == 0) else (h % 12)
    return f"{h_disp:02d}:{m:02d} {ampm}"


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = os.path.join(base_dir, "checkpoints", "best_st_transformer.pt")
    geo_path = os.path.join(base_dir, "data_cache", "pems08_geo.json")

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    scaler = StandardScaler(mean=checkpoint["scaler_mean"], std=checkpoint["scaler_std"])
    uses_y_time = bool(checkpoint.get("uses_y_time", False))

    traffic, timestamps, adj = load_pems_data("pems08")
    num_timesteps, num_nodes, _ = traffic.shape
    cfg.data.num_nodes = num_nodes

    with open(geo_path, "r", encoding="utf-8") as gf:
        geo_nodes = json.load(gf)

    train_end = int(num_timesteps * 0.6)
    val_end = int(num_timesteps * 0.8)

    # Empirical Historical Average per 5-min slot on TRAIN partition only
    train_traffic = traffic[:train_end, :, 0]
    train_slots = timestamps[:train_end, 0]
    ha_table = np.zeros((288, num_nodes), dtype=np.float32)
    for s in range(288):
        mask = (train_slots == s)
        ha_table[s] = np.mean(train_traffic[mask], axis=0) if np.any(mask) else np.mean(train_traffic, axis=0)

    # First 07:00 AM (slot 84) in TEST partition
    test_start_idx = val_end
    while test_start_idx < (num_timesteps - 312) and timestamps[test_start_idx, 0] != 84:
        test_start_idx += 1

    adj_tensor = torch.tensor(adj, dtype=torch.float32)
    model = STTransformer(cfg.data, cfg.model, static_adj=adj_tensor)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    num_windows = 288
    flow_slice = traffic[test_start_idx : test_start_idx + num_windows + 24, :, 0]
    flow_series = [[int(round(float(v))) for v in row] for row in flow_slice]

    preds_list = []
    time_strs = []
    obs_slots = []

    with torch.no_grad():
        for w in range(num_windows):
            s_begin = test_start_idx + w
            s_end = s_begin + 12
            r_end = s_end + 12
            x_raw = traffic[s_begin:s_end]
            x_time = timestamps[s_begin:s_end]
            y_time = timestamps[s_end:r_end]

            x_norm = scaler.transform(x_raw)
            x_t = torch.tensor(x_norm, dtype=torch.float32).unsqueeze(0)
            xt_t = torch.tensor(x_time, dtype=torch.long).unsqueeze(0)
            yt_t = torch.tensor(y_time, dtype=torch.long).unsqueeze(0)

            preds = model(x_t, xt_t, yt_t) if uses_y_time else model(x_t, xt_t)
            preds_inv = scaler.inverse_transform(preds).squeeze(0).squeeze(-1).cpu().numpy()
            preds_inv = np.maximum(0.0, preds_inv)

            slot_curr = int(x_time[-1, 0])
            obs_slots.append(slot_curr)
            time_strs.append(format_slot_time(slot_curr))
            preds_list.append([[round(float(v), 1) for v in step_row] for step_row in preds_inv])

        # Precompute Top-5 spatial coupling neighbors per node
        bias = model.compute_spatial_bias()
        bias_np = bias.detach().cpu().numpy() if bias is not None else adj

    spatial_influences = {}
    for n_idx in range(num_nodes):
        row = bias_np[n_idx].copy()
        row[n_idx] = -1.0
        top_idx = np.argsort(row)[::-1][:5]
        raw_vals = np.maximum(0.0, row[top_idx])
        total = float(raw_vals.sum()) if float(raw_vals.sum()) > 1e-8 else 1.0
        items = []
        for rank, idx in enumerate(top_idx, start=1):
            ii = int(idx)
            g = geo_nodes[ii] if ii < len(geo_nodes) else {}
            val = float(raw_vals[rank - 1])
            items.append({
                "rank": rank,
                "node_idx": ii,
                "name": g.get("name", f"Detector #{ii}"),
                "freeway": g.get("corridor", g.get("fwy", "PeMS08")),
                "lat": g.get("lat"),
                "lon": g.get("lon"),
                "weight": round(val, 4),
                "share_pct": round((val / total) * 100.0, 1),
            })
        spatial_influences[str(n_idx)] = items

    payload = {
        "dataset": "Caltrans PeMS08 (Test Split)",
        "source": "pytorch_static_24h_replay",
        "num_nodes": num_nodes,
        "num_windows": num_windows,
        "time_strs": time_strs,
        "obs_slots": obs_slots,
        "flow_series": flow_series,
        "ha_slots": [[round(float(v), 1) for v in row] for row in ha_table],
        "preds": preds_list,
        "spatial_influences": spatial_influences,
    }

    out_path = os.path.join(base_dir, "static_replay_24h.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"Exported {out_path} ({os.path.getsize(out_path):,} bytes)")


if __name__ == "__main__":
    main()
