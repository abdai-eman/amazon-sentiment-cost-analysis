"""
analyze_deepseek.py - Error analysis of the final DeepSeek R1 1.5B runs.

Reads the prediction CSVs written by deepseek.py and produces:
  - metrics (invalid = incorrect) with 95% bootstrap CIs (2,000 resamples, seed 123)
  - confusion matrices (including the invalid column)
  - invalid-output categories (refusal, off-label answer, truncation, other)
  - nothink answer-style analysis (short "Negative." vs full sentence)
  - accuracy by review-length quartile
  - paired comparison of the two modes (exact McNemar test)
  - timing statistics and cost extrapolations
Outputs: results/deepseek_error_analysis.txt, figures/deepseek_confusion.png

Usage (project root):
  python src/analyze_deepseek.py
  python src/analyze_deepseek.py --runs results/a.csv:labelA results/b.csv:labelB
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

SEED = 123
DEFAULT_RUNS = [
    "results/deepseek_final_nothink_cpu_n2000_predictions.csv:nothink (CPU)",
    "results/deepseek_final_think_cuda_n2000_predictions.csv:think (GPU)",
]
OUT_TXT = Path("results/deepseek_error_analysis.txt")
OUT_FIG = Path("figures/deepseek_confusion.png")


def scored(df):
    """Invalid (-1) -> wrong class, so it counts as incorrect everywhere."""
    return np.where(df["prediction"].isin([0, 1]), df["prediction"], 1 - df["label"])


def metrics(y, s):
    return {"accuracy": accuracy_score(y, s), "precision": precision_score(y, s, zero_division=0),
            "recall": recall_score(y, s, zero_division=0), "f1": f1_score(y, s, zero_division=0)}


def bootstrap_ci(y, s, n_boot=2000):
    rng = np.random.default_rng(SEED)
    y, s = np.asarray(y), np.asarray(s)
    acc, f1 = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        acc.append((y[i] == s[i]).mean())
        f1.append(f1_score(y[i], s[i], zero_division=0))
    return np.percentile(acc, [2.5, 97.5]), np.percentile(f1, [2.5, 97.5])


def final_answer(raw):
    text = str(raw).replace("\\n", "\n")
    return text.split("</think>", 1)[1] if "</think>" in text else text


def invalid_kind(row, mode):
    if row.prediction in (0, 1):
        return "valid"
    text = str(row.raw_output).replace("\\n", "\n")
    if mode == "think" and "</think>" not in text:
        return "truncated: reasoning hit token limit"
    ans = final_answer(text).strip().lower()
    if re.search(r"sorry|cannot|can't|unable|not able", ans):
        return "refusal"
    if re.match(r"(neutral|mixed)", ans):
        return f"off-label answer: {ans.split()[0].strip('.')}"
    return "no label in answer (rambling/truncated)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    args = ap.parse_args()

    runs = {}
    for spec in args.runs:
        path, label = spec.split(":", 1)
        df = pd.read_csv(path)
        df["mode"] = "think" if "think" in label and "nothink" not in label else "nothink"
        runs[label] = df

    lines = []
    out = lines.append
    out("DEEPSEEK R1 1.5B - ERROR ANALYSIS\n" + "=" * 60)

    for label, df in runs.items():
        mode = df["mode"].iloc[0]
        y, s = df["label"].to_numpy(), scored(df)
        m = metrics(y, s)
        (a_lo, a_hi), (f_lo, f_hi) = bootstrap_ci(y, s)
        valid = df["prediction"].isin([0, 1])
        out(f"\n### {label}   n={len(df)}  (label 0: {(y == 0).sum()}, label 1: {(y == 1).sum()})")
        out(f"accuracy {m['accuracy']:.4f} [95% CI {a_lo:.4f}-{a_hi:.4f}]  "
            f"precision {m['precision']:.4f}  recall {m['recall']:.4f}  "
            f"F1 {m['f1']:.4f} [95% CI {f_lo:.4f}-{f_hi:.4f}]")
        out(f"macro-F1 {f1_score(y, s, average='macro'):.4f}  negative-class recall "
            f"{recall_score(y, s, pos_label=0):.4f}  invalid rate {(~valid).mean():.4f}")
        out(f"valid-only (excluding invalid): accuracy "
            f"{accuracy_score(y[valid], df.loc[valid, 'prediction']):.4f}  "
            f"F1 {f1_score(y[valid], df.loc[valid, 'prediction']):.4f}")
        out("\nConfusion matrix (rows = true label, columns = prediction; -1 = invalid):")
        out(pd.crosstab(df["label"], df["prediction"]).to_string())

        df["kind"] = df.apply(lambda r: invalid_kind(r, mode), axis=1)
        out("\nOutput categories:")
        out(df["kind"].value_counts().to_string())
        for kind, g in df[df["kind"] != "valid"].groupby("kind"):
            out(f"  {kind}: true labels {g['label'].value_counts().to_dict()}; example: "
                f"{final_answer(g['raw_output'].iloc[0]).strip()[:100]!r}")

        if mode == "nothink":
            df["style"] = np.where(df["n_output_tokens"] <= 3, "short (<=3 tokens)", "sentence")
            out("\nAnswer style vs prediction:")
            out(pd.crosstab(df["style"], df["prediction"]).to_string())
            v = df[valid]
            acc_style = v.groupby("style").apply(
                lambda g: (g["label"] == g["prediction"]).mean(), include_groups=False)
            out("Accuracy of valid answers by style: " + str(acc_style.round(3).to_dict()))
            out("Most common short answers: " + str(
                df.loc[df["n_output_tokens"] <= 3, "raw_output"].value_counts().head(4).to_dict()))

        df["len_q"] = pd.qcut(df["n_input_tokens"], 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
        acc_len = df.groupby("len_q", observed=True).apply(
            lambda g: (g["label"] == g["prediction"]).mean(), include_groups=False)
        out("Accuracy by input-length quartile: " + str(acc_len.round(3).to_dict()))
        out(f"\nTiming per review: mean {df['wall_s'].mean():.2f}s, median {df['wall_s'].median():.2f}s, "
            f"p95 {df['wall_s'].quantile(.95):.2f}s, max {df['wall_s'].max():.2f}s")
        out(f"Output tokens: mean {df['n_output_tokens'].mean():.1f}, median "
            f"{df['n_output_tokens'].median():.0f}, p95 {df['n_output_tokens'].quantile(.95):.0f}, "
            f"max {df['n_output_tokens'].max()}; corr(time, tokens) = "
            f"{df['wall_s'].corr(df['n_output_tokens']):.3f}")
        if mode == "think":
            ok = df["prediction"] == df["label"]
            wrong = (~ok) & valid
            out(f"Reasoning length: correct {df.loc[ok, 'n_output_tokens'].mean():.0f} tokens vs "
                f"wrong (valid) {df.loc[wrong, 'n_output_tokens'].mean():.0f} tokens")
        total_s = df["wall_s"].sum()
        out(f"Inference total {total_s:,.0f}s ({total_s / 3600:.2f} h); extrapolated to 400,000 "
            f"reviews: {400_000 * df['wall_s'].mean() / 3600:,.0f} h (ESTIMATE, linear)")

    labels = list(runs)
    if len(labels) == 2:
        a, b = (runs[k] for k in labels)
        if (a["review_id"].values == b["review_id"].values).all():
            ca, cb = a["prediction"] == a["label"], b["prediction"] == b["label"]
            only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
            p = binomtest(only_a, only_a + only_b, 0.5).pvalue
            out(f"\n### Paired comparison: {labels[0]} vs {labels[1]} (same {len(a)} reviews)")
            out(f"both correct {int((ca & cb).sum())}, only {labels[0]} {only_a}, "
                f"only {labels[1]} {only_b}, both wrong {int((~ca & ~cb).sum())}")
            out(f"Exact McNemar test p = {p:.3g}")
            both_valid = a["prediction"].isin([0, 1]) & b["prediction"].isin([0, 1])
            out(f"Agreement where both valid: {(a.loc[both_valid, 'prediction'] == b.loc[both_valid, 'prediction']).mean():.3f}; "
                f"reviews invalid in both: {int((~a['prediction'].isin([0, 1]) & ~b['prediction'].isin([0, 1])).sum())}")
        else:
            out("\n(Runs do not share the same review order; paired test skipped.)")

    OUT_TXT.parent.mkdir(exist_ok=True)
    OUT_TXT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT_FIG.parent.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 3.8))
    axes = np.atleast_1d(axes)
    for ax, (label, df) in zip(axes, runs.items()):
        ct = pd.crosstab(df["label"], df["prediction"]).reindex(index=[0, 1], columns=[0, 1, -1], fill_value=0)
        ax.imshow(ct.values, cmap="Blues")
        for i in range(2):
            for j in range(3):
                v = ct.values[i, j]
                ax.text(j, i, f"{v}", ha="center", va="center",
                        color="white" if v > ct.values.max() / 2 else "black", fontsize=12)
        ax.set_xticks(range(3), ["negative", "positive", "invalid"])
        ax.set_yticks(range(2), ["negative", "positive"])
        ax.set_xlabel("Prediction")
        ax.set_ylabel("True label")
        ax.set_title(label)
    fig.suptitle("DeepSeek R1 1.5B confusion matrices (n=2,000 shared reviews)")
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=150)
    print(f"\nSaved {OUT_TXT} and {OUT_FIG}")


if __name__ == "__main__":
    sys.exit(main())
