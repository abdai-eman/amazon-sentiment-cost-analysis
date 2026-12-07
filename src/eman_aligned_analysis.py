"""Reproduce all Phi-3 aligned classifications and summary from the compact GitHub artifact.

Requires pandas, scikit-learn, scipy. Run from repository root:
    python src/eman_aligned_analysis.py
Raw model text and individual timings are retained only in the original ZIP export.
"""
import base64
import hashlib
import json
from pathlib import Path
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "eman"

def reconstruct():
    obj = json.loads((RESULTS / "aligned_predictions_compact.json").read_text())
    df = pd.read_csv(ROOT / "data/samples/shared_test_ranked.csv",
                     keep_default_na=False).sort_values("sample_rank").head(obj["n"]).copy()
    ids_sha = hashlib.sha256("\n".join(df.review_id.astype(str)).encode()).hexdigest()
    assert ids_sha == obj["sample_ids_sha256"], "Ranked test review IDs changed"
    assert len(df) == obj["n"] and len(set(df.review_id)) == len(df)
    for name in ("q4", "q8"):
        payload = base64.b64decode(obj[name]["packed_base64"])
        assert len(payload) * 4 == obj["n"], "Packed predictions have wrong length"
        vals = [(byte >> (2 * j)) & 3 for byte in payload for j in range(4)]
        assert set(vals).issubset({0, 1, 2}), "Unknown prediction encoding"
        df[name + "_prediction"] = [(-1 if v == 2 else v) for v in vals]
    return df

def metrics(df, name):
    labels = df.label.astype(int).tolist()
    preds = df[name + "_prediction"].astype(int).tolist()
    # Antony's convention: invalid (-1) is always an incorrect prediction.
    scored = [p if p in (0, 1) else 1 - y for y, p in zip(labels, preds)]
    result = {"n": len(df), "accuracy": float(accuracy_score(labels, scored)),
              "invalid_count": preds.count(-1)}
    for avg in ("binary", "macro"):
        p, r, f, _ = precision_recall_fscore_support(
            labels, scored, average=avg, zero_division=0)
        result.update({"precision_" + avg: float(p),
                       "recall_" + avg: float(r), "f1_" + avg: float(f)})
    return result

def main():
    df = reconstruct()
    # Classifications are exact; title and content can be joined from shared samples.
    cols = ["sample_rank", "review_id", "label", "q4_prediction", "q8_prediction"]
    df[cols].to_csv(RESULTS / "aligned_reconstructed_predictions.csv", index=False)
    m4, m8 = metrics(df, "q4"), metrics(df, "q8")
    assert abs(m4["accuracy"] - 0.952) < 1e-12
    assert abs(m8["accuracy"] - 0.951) < 1e-12
    assert abs(m4["f1_macro"] - 0.9519595980219364) < 1e-12
    assert abs(m8["f1_macro"] - 0.9509497725671088) < 1e-12
    ok4 = df.q4_prediction == df.label
    ok8 = df.q8_prediction == df.label
    q4_only = int((ok4 & ~ok8).sum())
    q8_only = int((~ok4 & ok8).sum())
    n_discordant = q4_only + q8_only
    paired = {"both_correct": int((ok4 & ok8).sum()),
              "q4_correct_only": q4_only,
              "q8_correct_only": q8_only,
              "both_wrong": int((~ok4 & ~ok8).sum()),
              "mcnemar_exact_p": float(binomtest(min(q4_only, q8_only),
                                                    n_discordant, 0.5).pvalue)}
    df.loc[~ok4 | ~ok8, cols].to_csv(
        RESULTS / "aligned_disagreements_and_errors.csv", index=False)
    print(json.dumps({"q4": m4, "q8": m8, "paired": paired}, indent=2))

if __name__ == "__main__":
    main()
