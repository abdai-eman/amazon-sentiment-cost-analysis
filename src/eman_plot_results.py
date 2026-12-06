"""Generate figures from published Phi-3 benchmark summary."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    root = Path("results/eman")
    df = pd.read_csv(root / "benchmark_summary.csv")
    labels = df.device + " " + df.quantization + " " + df.prompt_mode
    for column, title, scale in [
        ("accuracy", "Accuracy (%)", 100),
        ("f1_macro", "Macro F1 (%)", 100),
        ("inference_wall_seconds", "Inference time (seconds)", 1),
        ("invalid_count", "Invalid predictions", 1),
        ("peak_rss_mib", "Peak host RSS (MiB)", 1),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.barh(labels, df[column] * scale)
        ax.set_xlabel(title)
        ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig(root / (column + ".png"), dpi=180)
        plt.close(fig)

if __name__ == "__main__":
    main()
