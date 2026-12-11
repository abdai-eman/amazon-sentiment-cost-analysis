"""
compare_models.py - Merge all model results into one table and draw the graphs.

    python src/compare_models.py
Outputs: results/comparison_table.csv and figures/comparison_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # draw to files, no window
import matplotlib.pyplot as plt
import pandas as pd

N_FULL = 400_000                 # reviews in the full test set (for the estimate)


def from_baseline():
    df = pd.read_csv("results/baseline_summary.csv")
    r = df[df["run"] == "baseline_n2000"].iloc[-1]      # latest n=2000 run
    return [{"model": "Logistic regression", "hardware": "CPU (AMD laptop)",
             "n": r["n"], "accuracy": r["accuracy"], "f1": r["f1"],
             "invalid_rate": r["invalid_rate"],
             "inference_wall_s": r["inference_wall_s"],
             "inference_cpu_s": r["inference_cpu_s"],
             "reviews_per_s": r["reviews_per_s"], "peak_ram_mib": r["peak_ram_mb"]}]


def from_deepseek():
    df = pd.read_csv("results/deepseek_summary.csv")
    rows = []
    for _, r in df[df["run"].str.startswith("deepseek_final")].iterrows():
        gpu = r["device"] == "cuda"
        rows.append({"model": f"DeepSeek R1 1.5B ({r['mode']})",
                     "hardware": r["gpu"] if gpu else "CPU (Intel)",
                     "n": r["n"], "accuracy": r["accuracy"], "f1": r["f1"],
                     "invalid_rate": r["invalid_rate"],
                     "inference_wall_s": r["inference_wall_s"],
                     "inference_cpu_s": r["inference_cpu_s"],
                     "reviews_per_s": r["reviews_per_s"], "peak_ram_mib": r["peak_ram_mb"]})
    return rows


def from_eman():
    df = pd.read_csv("results/eman/benchmark_summary_aligned.csv")
    rows = []
    for _, r in df.iterrows():
        q4 = r["quantization"].startswith("Q4")
        bits = "4-bit" if q4 else "8-bit"
        # process CPU time is stored in Eman's per-run JSON files, not in the CSV
        with open(f"results/eman/aligned_gpu_{'q4' if q4 else 'q8'}.json") as f:
            run = json.load(f)
        rows.append({"model": f"Phi-3 Mini {bits}", "hardware": r["hardware"],
                     "n": r["n"], "accuracy": r["accuracy"], "f1": r["f1_binary"],
                     "invalid_rate": r["invalid_count"] / r["n"],
                     "inference_wall_s": r["inference_wall_seconds"],
                     "inference_cpu_s": run["inference_cpu_seconds"],
                     "reviews_per_s": r["reviews_per_second"],
                     "peak_ram_mib": float(str(r["peak_host_memory"]).split()[0])})
    return rows


def main():
    table = pd.DataFrame(from_baseline() + from_deepseek() + from_eman())
    table["est_hours_400k"] = N_FULL / table["reviews_per_s"] / 3600
    table = table.round(4)

    Path("results").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)
    table.to_csv("results/comparison_table.csv", index=False)
    print(table.to_string(index=False))

    # Graph 1: quality vs speed (log scale, speeds differ by x100,000)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(table["reviews_per_s"], table["accuracy"], s=60)
    for _, r in table.iterrows():
        dy = -14 if "8-bit" in r["model"] else 6     # avoid overlapping labels
        ax.annotate(r["model"], (r["reviews_per_s"], r["accuracy"]),
                    textcoords="offset points", xytext=(6, dy), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Reviews per second (log scale)")
    ax.set_ylabel("Accuracy on shared 2,000 reviews")
    ax.set_title("Classification quality vs inference speed")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("figures/comparison_quality_vs_speed.png", dpi=150)

    # Graph 2: peak RAM
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(table["model"], table["peak_ram_mib"])
    ax.set_xlabel("Peak host RAM (MiB)")
    ax.set_title("Peak memory during inference")
    fig.tight_layout()
    fig.savefig("figures/comparison_peak_ram.png", dpi=150)

    # Graph 3: estimated time for 400,000 reviews
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(table["model"], table["est_hours_400k"])
    ax.set_xscale("log")
    ax.set_xlabel("Estimated hours for 400,000 reviews (log scale)")
    ax.set_title("Cost of classifying the full test set")
    fig.tight_layout()
    fig.savefig("figures/comparison_time_400k.png", dpi=150)

    print("Saved results/comparison_table.csv and 3 graphs in figures/")


if __name__ == "__main__":
    main()