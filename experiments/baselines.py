import os
import sys
import json
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from data.pems import load_pems_data
from utils.metrics import compute_all_metrics

def evaluate_empirical_baselines(dataset_name="pems08", train_ratio=0.6, val_ratio=0.2, out_path=None):
    """
    Computes exact non-parametric baselines (Historical Average & Persistence)
    on the EXACT same chronological TEST split and sliding windows (len - 24 + 1 = 3,549)
    used by SpatiotemporalDataset and evaluate.py.
    """
    print(f"Loading {dataset_name.upper()} dataset for empirical baseline evaluation...")
    traffic, timestamps, adj = load_pems_data(dataset_name=dataset_name)

    num_timesteps = len(traffic)
    train_end = int(num_timesteps * train_ratio)
    val_end = int(num_timesteps * (train_ratio + val_ratio))

    train_traffic = traffic[:train_end, :, 0]
    train_tod = timestamps[:train_end, 0]

    ha_table = np.zeros((288, traffic.shape[1]), dtype=np.float32)
    for slot in range(288):
        mask = (train_tod == slot)
        ha_table[slot] = np.mean(train_traffic[mask], axis=0) if np.any(mask) else np.mean(train_traffic, axis=0)

    test_traffic = traffic[val_end:, :, 0]   # 3,572 timesteps for PeMS08
    test_tod = timestamps[val_end:, 0]
    num_test_samples = len(test_traffic) - 24 + 1  # Exact match to SpatiotemporalDataset (3,549 windows)

    ha_preds, pers_preds, ground_truth = [], [], []
    for i in range(num_test_samples):
        y_true = test_traffic[i + 12 : i + 24]
        last_val = test_traffic[i + 11]
        y_ha = ha_table[test_tod[i + 12 : i + 24]]
        y_pers = np.tile(last_val, (12, 1))
        ha_preds.append(y_ha)
        pers_preds.append(y_pers)
        ground_truth.append(y_true)

    ha_t = torch.from_numpy(np.array(ha_preds))
    pers_t = torch.from_numpy(np.array(pers_preds))
    gt_t = torch.from_numpy(np.array(ground_truth))

    def get_metrics(preds_t):
        ov = compute_all_metrics(preds_t, gt_t)
        h3 = compute_all_metrics(preds_t[:, 2], gt_t[:, 2])
        h6 = compute_all_metrics(preds_t[:, 5], gt_t[:, 5])
        h12 = compute_all_metrics(preds_t[:, 11], gt_t[:, 11])
        return {
            "h3": round(h3["MAE"], 2),
            "h6": round(h6["MAE"], 2),
            "h12": round(h12["MAE"], 2),
            "avg_mae": round(ov["MAE"], 2),
            "avg_rmse": round(ov["RMSE"], 2),
            "avg_mape": round(ov["MAPE"], 2),
        }

    ha_m = get_metrics(ha_t)
    pers_m = get_metrics(pers_t)

    print("\n" + "=" * 72)
    print(f"  EMPIRICAL BASELINES ON {dataset_name.upper()} TEST SPLIT ({len(test_traffic)} steps / {num_test_samples} windows)")
    print("=" * 72)
    print(f"{'Model':<25} | {'15m MAE':<8} | {'30m MAE':<8} | {'60m MAE':<8} | {'Avg MAE':<8} | {'RMSE':<8} | {'MAPE%':<7}")
    print("-" * 72)
    print(f"{'Historical Average (HA)':<25} | {ha_m['h3']:<8} | {ha_m['h6']:<8} | {ha_m['h12']:<8} | {ha_m['avg_mae']:<8} | {ha_m['avg_rmse']:<8} | {ha_m['avg_mape']:<7}")
    print(f"{'Persistence (Last Step)':<25} | {pers_m['h3']:<8} | {pers_m['h6']:<8} | {pers_m['h12']:<8} | {pers_m['avg_mae']:<8} | {pers_m['avg_rmse']:<8} | {pers_m['avg_mape']:<7}")
    print("=" * 72)

    results = [
        {
            "model": "Historical Average (HA)",
            "paradigm": "Non-parametric Baseline (Train Slot Mean)",
            "mae_15m": ha_m["h3"],
            "mae_30m": ha_m["h6"],
            "mae_60m": ha_m["h12"],
            "mae_avg": ha_m["avg_mae"],
            "rmse_avg": ha_m["avg_rmse"],
            "mape_avg": ha_m["avg_mape"],
            "complexity": "O(1)",
            "source": "empirical_test_evaluation",
            "protocol": f"{len(test_traffic)} test timesteps / {num_test_samples} sliding windows"
        },
        {
            "model": "Persistence (Last Step)",
            "paradigm": "Non-parametric Baseline (t -> t+1..12)",
            "mae_15m": pers_m["h3"],
            "mae_30m": pers_m["h6"],
            "mae_60m": pers_m["h12"],
            "mae_avg": pers_m["avg_mae"],
            "rmse_avg": pers_m["avg_rmse"],
            "mape_avg": pers_m["avg_mape"],
            "complexity": "O(1)",
            "source": "empirical_test_evaluation",
            "protocol": f"{len(test_traffic)} test timesteps / {num_test_samples} sliding windows"
        }
    ]

    if out_path:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
    return results

if __name__ == "__main__":
    evaluate_empirical_baselines()
