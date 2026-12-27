"""GPU-only seed-sensitivity extension for the frozen Dev activity MLP protocol.

The new seeds are fixed before execution. Only configured fit sessions train the
MLP, and only the configured calibration sessions fit Platt maps and thresholds.
Development held-out subsets are reported as sensitivity diagnostics. No model,
threshold, or seed is selected from those outputs. No audio is decoded here.
"""
from __future__ import annotations
import hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.target_benchmark.stage2 import read_dataset, probability_metrics, choose_cut

CONFIG_PATH = ROOT / "configs/target_speaker_stage2.json"
LOCAL = ROOT / "results/local/target_speaker_v1/stage2"
PUBLIC = ROOT / "results/public/target_speaker_v1/stage2"
SEEDS = list(range(45, 55))
ALPHA = 0.01
TOL = 1e-5
PATIENCE = 10
BATCH_SIZE = 200
MAX_EPOCHS = 250


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metric_row(seed, part, mask, y, p, threshold, fit_seconds, epochs, peak_alloc, peak_reserved):
    m = probability_metrics(y[mask], p[mask])
    yy = y[mask].astype(bool)
    pred = p[mask] >= threshold
    return {
        "seed": seed, "partition": part, **m,
        "calibration_threshold": float(threshold),
        "recall_at_calibration_threshold": float((pred & yy).sum() / max(1, yy.sum())),
        "false_positive_rate_at_calibration_threshold": float((pred & ~yy).sum() / max(1, (~yy).sum())),
        "fit_seconds": float(fit_seconds), "epochs": int(epochs),
        "peak_allocated_mib": float(peak_alloc / 2**20),
        "peak_reserved_mib": float(peak_reserved / 2**20),
    }


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. No CPU fallback is permitted for this GPU audit.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    dataset, x, y, _ = read_dataset(LOCAL)
    rows = dataset["rows"]
    fit = np.zeros(len(y), dtype=bool)
    cal = np.zeros(len(y), dtype=bool)
    parts = {name: np.zeros(len(y), dtype=bool) for name in
             ("fit", "calibration", "development_evaluation", "internal_eval1", "internal_eval2")}
    for row in rows:
        mask = slice(row["start"], row["end"])
        if row["registration"] == "same_session":
            if row["partition"] == "fit": fit[mask] = True
            elif row["partition"] == "calibration": cal[mask] = True
            elif row["partition"] == "evaluation": parts["development_evaluation"][mask] = True
            if row["subset"] in ("internal_eval1", "internal_eval2"):
                parts[row["subset"]][mask] = True
    if not fit.any() or not cal.any() or np.any(fit & cal):
        raise ValueError("Fit/calibration masks are invalid.")

    # Standardization is estimated from the fit partition only.
    mean = x[fit].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x[fit].std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-8] = 1.0
    xs = ((x - mean) / scale).astype(np.float32, copy=False)
    xt = torch.from_numpy(xs).to(device)
    yt = torch.from_numpy(y.astype(np.float32, copy=False)).to(device)
    fit_ids = torch.from_numpy(np.flatnonzero(fit)).to(device)

    out_rows = []
    seed_thresholds = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
        model = nn.Sequential(nn.Linear(x.shape[1], config["hidden_units"]), nn.ReLU(),
                              nn.Linear(config["hidden_units"], 1)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        best_loss = float("inf")
        best_state = None
        stale = 0
        start = time.perf_counter()
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            order = fit_ids[torch.randperm(len(fit_ids), device=device)]
            for batch_start in range(0, len(order), BATCH_SIZE):
                batch = order[batch_start:batch_start + BATCH_SIZE]
                optimizer.zero_grad(set_to_none=True)
                logits = model(xt[batch]).squeeze(-1)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, yt[batch])
                penalty = sum((layer.weight.square().sum() for layer in model if isinstance(layer, nn.Linear)))
                loss = loss + (ALPHA / (2 * len(fit_ids))) * penalty
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                full = model(xt[fit_ids]).squeeze(-1)
                current = nn.functional.binary_cross_entropy_with_logits(full, yt[fit_ids])
                current = current + (ALPHA / (2 * len(fit_ids))) * sum(
                    layer.weight.square().sum() for layer in model if isinstance(layer, nn.Linear))
                value = float(current.item())
            if value < best_loss - TOL:
                best_loss = value
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        fit_seconds = time.perf_counter() - start
        if best_state is None:
            raise RuntimeError(f"No finite checkpoint for seed {seed}")
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            logits = model(xt).squeeze(-1).cpu().numpy().astype(np.float64)
        calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        calibrator.fit(logits[cal].reshape(-1, 1), y[cal])
        probability = calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
        threshold, _ = choose_cut(y[cal], probability[cal], config["threshold_grid"],
                                  config["minimum_calibration_recall"])
        seed_thresholds.append(float(threshold))
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        for part, mask in parts.items():
            if mask.any():
                out_rows.append(metric_row(seed, part, mask, y, probability, threshold,
                                           fit_seconds, epoch, peak_alloc, peak_reserved))
        print(f"seed={seed} epochs={epoch} fit_seconds={fit_seconds:.3f} threshold={threshold:.2f} "
              f"peak_allocated_mib={peak_alloc/2**20:.1f} peak_reserved_mib={peak_reserved/2**20:.1f}",
              flush=True)

    PUBLIC.mkdir(parents=True, exist_ok=True)
    csv_path = PUBLIC / "gpu_seed_stability.csv"
    columns = list(out_rows[0])
    import csv
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader(); writer.writerows(out_rows)
    summary = {}
    for part in parts:
        rr = [r for r in out_rows if r["partition"] == part]
        if rr:
            summary[part] = {}
            for key in ("brier", "nll", "ece_10_equal_width", "auroc", "average_precision",
                        "recall_at_calibration_threshold", "false_positive_rate_at_calibration_threshold"):
                values = np.asarray([r[key] for r in rr], dtype=float)
                summary[part][key] = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                                      "min": float(values.min()), "max": float(values.max())}
    manifest = {
        "experiment": "GPU training-seed extension for the existing 16-unit frame activity MLP",
        "protocol": "New seeds 45-54 fixed before run. Fit uses same-session frames from configured Dev fit sessions only. Platt maps and a 95%-recall threshold are fitted on configured Dev calibration sessions only. No Eval1/Eval2 audio, labels, or outputs are used.",
        "diagnostic_partitions": "Official-Dev evaluation and internal held-out Dev speaker subsets are reported for seed sensitivity only. They do not select a seed, architecture, calibration map, or threshold.",
        "training": {"framework": "PyTorch", "device": torch.cuda.get_device_name(device), "hidden_units": int(config["hidden_units"]),
                     "optimizer": "Adam lr=0.001", "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
                     "early_stop": {"criterion": "fit loss improvement", "tolerance": TOL, "patience_epochs": PATIENCE},
                     "l2_alpha": ALPHA, "seeds": SEEDS, "scaler_fit_partition": "fit only"},
        "gpu_memory": {"max_allocated_mib": max(r["peak_allocated_mib"] for r in out_rows),
                       "max_reserved_mib": max(r["peak_reserved_mib"] for r in out_rows)},
        "thresholds_by_seed": seed_thresholds, "summary": summary,
        "counts": {"fit_frames": int(fit.sum()), "calibration_frames": int(cal.sum()),
                   **{k: int(v.sum()) for k, v in parts.items()}},
        "input_sha256": {"config": sha256(CONFIG_PATH), "dataset": sha256(LOCAL / "dataset.json"),
                         "frames": sha256(LOCAL / "frames.npz")},
        "script_sha256": sha256(Path(__file__)), "csv": csv_path.name,
        "scope": "Exploratory seed-sensitivity extension. It adds probability diagnostics only and does not alter the frozen ASR routing or locked Eval1/Eval2 results.",
    }
    json_path = PUBLIC / "gpu_seed_stability.json"
    json_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "summary": summary,
                      "gpu_memory": manifest["gpu_memory"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
