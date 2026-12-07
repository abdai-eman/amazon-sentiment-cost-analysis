"""Produce regenerable publication charts from committed aligned statistics.

python src/eman_aligned_plots.py  # requires matplotlib
Figures are SVG to remain crisp in the GitHub report.
"""
from pathlib import Path
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "eman"
OUT.mkdir(parents=True, exist_ok=True)
models = ["Phi-3 Q4 (T4)", "Phi-3 Q8 (T4)",
          "DeepSeek no-think (CPU)", "DeepSeek think (RTX 3060 Ti)"]
accuracy = [95.20,95.10,61.75,85.15]
macro_f1 = [95.195959802,95.094977257,56.90,85.01]
seconds = [221.088547917,227.538568176,5188.35,26839.33]
fig, ax = plt.subplots(figsize=(11,5))
ax.barh([i-.2 for i in range(4)], accuracy, height=.38, label="Accuracy")
ax.barh([i+.2 for i in range(4)], macro_f1, height=.38, label="Macro F1")
ax.set_yticks(range(4),models)
ax.set_xlim(0,105);ax.invert_yaxis();ax.legend();ax.set_xlabel("Percentage (%)")
ax.set_title("Sentiment quality: n=2,000, configuration comparison")
fig.tight_layout();fig.savefig(OUT/"aligned_quality.svg");plt.close(fig)
fig, ax = plt.subplots(figsize=(11,5))
ax.barh(models,seconds);ax.set_xscale("log");ax.invert_yaxis()
ax.set_xlabel("Sum of inference time (seconds, log scale)")
ax.set_title("Inference time: different systems and token budgets")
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
