"""
benchmark.py - Measure cost and quality of the logistic regression baseline.

    python src/benchmark.py --input data/samples/shared_test_ranked.parquet --n 2000 --tag n2000
    python src/benchmark.py --input data/processed/test --tag full
Run each command separately, so peak RAM is measured per run.
"""
import argparse
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import psutil

from evaluation import compute_metrics


def peak_ram_mb() -> float:
    """Highest memory (RAM) this process has used so far, in MiB (2**20 bytes).

    Works on Windows, Linux and macOS:
    - Windows: psutil gives the peak working set directly (peak_wset, bytes).
    - Linux/macOS: the standard 'resource' module gives ru_maxrss,
      in kilobytes on Linux but in bytes on macOS.
    """
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):                      # Windows
        return mi.peak_wset / 2**20
    import resource                                   # Linux / macOS only
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":                      # macOS: bytes
        return peak / 2**20
    return peak / 2**10                               # Linux: kilobytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--n", type=int, default=None)   # None = use all rows
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    # 1. Load the data (same order as the other models)
    df = pd.read_parquet(args.input)
    if "sample_rank" in df.columns:
        df = df.sort_values("sample_rank")
    if args.n:
        df = df.head(args.n)
    df = df.reset_index(drop=True)
    text = df["title"] + " " + df["content"]

    # 2. Load the model (timed separately)
    t0, c0 = time.perf_counter(), time.process_time()
    model = joblib.load("models/baseline_logreg.joblib")
    load_wall, load_cpu = time.perf_counter() - t0, time.process_time() - c0

    # 3. Predict (this is the inference cost)
    t0, c0 = time.perf_counter(), time.process_time()
    preds = model.predict(text)
    inf_wall, inf_cpu = time.perf_counter() - t0, time.process_time() - c0

    # 4. Score with the shared evaluation code
    m = compute_metrics(df["label"], preds)

    # 5. Save per-review predictions (same columns as the other models)
    Path("results").mkdir(exist_ok=True)
    out = df[["review_id", "label"]].copy()
    out["prediction"] = preds
    out.to_csv(f"results/baseline_{args.tag}_predictions.csv", index=False)

    # 6. Add one summary row to results/baseline_summary.csv
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": "TF-IDF + logistic regression", "run": f"baseline_{args.tag}",
        "input": args.input, "n": len(df), "device": "cpu",
        "accuracy": round(m["accuracy"], 4), "precision": round(m["precision"], 4),
        "recall": round(m["recall"], 4), "f1": round(m["f1"], 4),
        "invalid_rate": m["invalid_rate"],
        "load_wall_s": round(load_wall, 3), "load_cpu_s": round(load_cpu, 3),
        "inference_wall_s": round(inf_wall, 3), "inference_cpu_s": round(inf_cpu, 3),
        "reviews_per_s": round(len(df) / inf_wall, 1),
        "peak_ram_mb": round(peak_ram_mb(), 1),
        "cpu": platform.processor(), "python": platform.python_version(),
    }
    path = Path("results/baseline_summary.csv")
    row = pd.DataFrame([summary])
    if path.exists():
        row = pd.concat([pd.read_csv(path), row], ignore_index=True)
    row.to_csv(path, index=False)

    for k, v in summary.items():
        print(f"{k:<17} {v}")


if __name__ == "__main__":
    main()