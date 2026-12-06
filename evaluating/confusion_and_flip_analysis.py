"""Compute confusion matrices (B0, B2, PQVE, LAVE) and paired prediction flips (LAVE vs PQVE) on test splits.

Verifies frozen prediction files against benchmark locks before reading labels, then writes
evaluating/results/pen1/confusion_and_flip_summary.json so every table cell in Chapter 5 has a single
verified JSON source.

Run from the repository root:
    python evaluating/confusion_and_flip_analysis.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LABELS = REPO / "GRACE/output/frozen_inputs/inputs.parquet"
LAVE_PREDS = REPO / "LAVE/output/test/frozen_test_predictions.csv"
PQVE_PREDS = REPO / "PQVE/output/test/frozen_test_predictions.csv"
BENCHMARK = REPO / "evaluating/results/pen1/benchmark.json"
DEFAULT_OUT = REPO / "evaluating/results/pen1/confusion_and_flip_summary.json"
DATASETS = ("devign", "reveal")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load_thresholds(benchmark: dict) -> dict[str, dict[str, float]]:
    taus: dict[str, dict[str, float]] = {ds: {} for ds in DATASETS}
    for ev in benchmark["evaluations"]:
        a_name, b_name = ev["A"], ev["B"]
        for ds in DATASETS:
            t = ev["datasets"][ds].get("tau", {})
            if a_name in ("P_post", "P_pre", "B2", "B0") and t.get("A") is not None:
                taus[ds][a_name] = float(t["A"])
            if b_name in ("P_post", "P_pre", "B2", "B0") and t.get("B") is not None:
                taus[ds][b_name] = float(t["B"])
    return taus


def confusion_stats(y: np.ndarray, scores: np.ndarray, tau: float) -> dict:
    pred = (scores >= tau).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(y) if len(y) else 0.0
    return {
        "tau": float(round(tau, 6)),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "precision": float(precision),
        "recall": float(recall),
        "F1": float(f1),
        "accuracy": float(accuracy),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute confusion matrices and LAVE vs PQVE paired flip summary.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    lave_sha = sha256(LAVE_PREDS)
    pqve_sha = sha256(PQVE_PREDS)
    if lave_sha != benchmark["step7_predictions_sha256"]:
        raise RuntimeError(f"LAVE predictions SHA-256 mismatch: {lave_sha} != {benchmark['step7_predictions_sha256']}")
    if pqve_sha != benchmark["pqve_predictions_sha256"]:
        raise RuntimeError(f"PQVE predictions SHA-256 mismatch: {pqve_sha} != {benchmark['pqve_predictions_sha256']}")

    taus = load_thresholds(benchmark)
    labels_df = pd.read_parquet(LABELS, columns=["id", "dataset", "split", "target_label"])
    labels_df = labels_df[labels_df["split"] == "test"]
    lave_df = pd.read_csv(LAVE_PREDS, dtype={"id": str})
    pqve_df = pd.read_csv(PQVE_PREDS, dtype={"id": str})

    merged = (
        labels_df.merge(lave_df, on=["dataset", "id"], how="inner")
        .merge(pqve_df, on=["dataset", "id"], how="inner")
    )

    out = {
        "schema": "confusion_and_flip_summary_v1",
        "step7_predictions_sha256": lave_sha,
        "pqve_predictions_sha256": pqve_sha,
        "datasets": {},
    }

    for ds in DATASETS:
        sub = merged[merged["dataset"] == ds]
        y = sub["target_label"].to_numpy(dtype=int)
        ds_taus = taus[ds]

        models_out = {}
        binary_preds = {}
        for display_name, col_name in [("B0", "B0"), ("B2", "B2"), ("PQVE", "P_pre"), ("LAVE", "P_post")]:
            tau = ds_taus[col_name]
            scores = sub[col_name].to_numpy(dtype=np.float64)
            models_out[display_name] = confusion_stats(y, scores, tau)
            binary_preds[display_name] = (scores >= tau).astype(int)

        c_lave = binary_preds["LAVE"] == y
        c_pqve = binary_preds["PQVE"] == y
        fixed_total = int((c_lave & ~c_pqve).sum())
        broke_total = int((~c_lave & c_pqve).sum())

        out["datasets"][ds] = {
            "n": int(len(sub)),
            "positive": int((y == 1).sum()),
            "negative": int((y == 0).sum()),
            "models": models_out,
            "lave_vs_pqve_paired_flips": {
                "both_correct": int((c_lave & c_pqve).sum()),
                "lave_fixed_pqve_total": fixed_total,
                "lave_fixed_fn_to_tp": int((c_lave & ~c_pqve & (y == 1)).sum()),
                "lave_fixed_fp_to_tn": int((c_lave & ~c_pqve & (y == 0)).sum()),
                "lave_broke_pqve_total": broke_total,
                "lave_broke_tp_to_fn": int((~c_lave & c_pqve & (y == 1)).sum()),
                "lave_broke_tn_to_fp": int((~c_lave & c_pqve & (y == 0)).sum()),
                "both_wrong": int((~c_lave & ~c_pqve).sum()),
                "net_gain": fixed_total - broke_total,
            },
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
