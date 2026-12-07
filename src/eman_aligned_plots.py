"""Produce regenerable publication charts from committed aligned statistics.

python src/eman_aligned_plots.py  # requires matplotlib
Figures are SVG to remain crisp in the GitHub report.
"""
from pathlib import Path
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "eman"
OUT.mkdir(parents=True, exist_ok=True)
import csv
with (ROOT / "results/eman/benchmark_summary_aligned.csv").open() as f:
    rows = list(csv.DictReader(f))
assert all(r["model"] == "Phi-3 Mini" for r in rows)
models = ["Phi-3 " + r["quantization"] for r in rows]
accuracy = [100 * float(r["accuracy"]) for r in rows]
macro_f1 = [100 * float(r["f1_macro"]) for r in rows]
seconds = [float(r["inference_wall_seconds"]) for r in rows]
fig, ax = plt.subplots(figsize=(11,5))
ax.barh([i-.2 for i in range(len(models))], accuracy, height=.38, label="Accuracy")
ax.barh([i+.2 for i in range(len(models))], macro_f1, height=.38, label="Macro F1")
ax.set_yticks(range(len(models)),models)
ax.set_xlim(0,105);ax.invert_yaxis();ax.legend();ax.set_xlabel("Percentage (%)")
ax.set_title("Sentiment quality: n=2,000, Phi-3 quantization comparison")
fig.tight_layout();fig.savefig(OUT/"aligned_quality.svg");plt.close(fig)
fig, ax = plt.subplots(figsize=(11,5))
ax.barh(models,seconds);ax.invert_yaxis()
ax.set_xlabel("Sum of inference time (seconds)")
ax.set_title("Phi-3 aligned inference time (concurrent T4 runs)")
fig.tight_layout();fig.savefig(OUT/"aligned_runtime.svg");plt.close(fig)
fig, (a,b) = plt.subplots(1,2,figsize=(11,5))
a.bar(["Q4","Q8"],[2.39323136,4.061221376]);a.set_ylabel("GB");a.set_title("GGUF size")
b.bar(["Q4","Q8"],[2726.92578125/1024,4319.328125/1024]);b.set_ylabel("GiB");b.set_title("Peak process RSS (not VRAM)")
fig.tight_layout();fig.savefig(OUT/"aligned_memory.svg");plt.close(fig)
fig, ax = plt.subplots(figsize=(11,5))
xs=[0,1];bottom=[0,0]
for lbl,vals in [("False positive",[17,16]),("False negative",[70,74]),("Invalid",[9,8])]:
    ax.bar(xs,vals,bottom=bottom,label=lbl)
    bottom=[bottom[i]+vals[i] for i in range(2)]
ax.set_xticks(xs,["Q4","Q8"]);ax.set_ylabel("Review count")
ax.set_title("Error composition on shared 2,000-review sample")
ax.legend();fig.tight_layout();fig.savefig(OUT/"aligned_errors.svg");plt.close(fig)

# Historical protocol: deliberately separate figures.
with (ROOT / "results/eman/benchmark_summary.csv").open() as f:
    old = list(csv.DictReader(f))
labels = [r["device"].upper()+" "+r["quantization"]+" "+r["prompt_mode"] for r in old]
for filename, columns, scale, xlabel in [("legacy_quality", ["accuracy","f1_macro"],100,"Percent"), ("legacy_runtime",["inference_wall_seconds"],1,"Seconds"), ("legacy_invalid",["invalid_count"],1,"Invalid predictions")]:
    fig, ax = plt.subplots(figsize=(10,5))
    for j,col in enumerate(columns):
        ax.barh([i+(j-(len(columns)-1)/2)*.35 for i in range(len(old))],[float(r[col])*scale for r in old],height=.34,label=col)
    ax.set_yticks(range(len(old)),labels); ax.invert_yaxis(); ax.set_xlabel(xlabel); ax.set_title("Phi-3 historical eight-token protocol")
    if filename=="legacy_runtime": ax.set_xscale("log")
    if len(columns)>1: ax.legend()
    fig.tight_layout(); fig.savefig(OUT/(filename+".svg")); plt.close(fig)
