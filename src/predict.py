"""
predict.py - Mock deployment: classify a single review from the command line.

Uses the trained baseline saved by src/baseline.py (models/baseline_logreg.joblib).

Usage (project root, .venv active):
    python src/predict.py "Broke after two days, total waste of money."
    python src/predict.py --title "Love it" "Works perfectly and arrived early."
"""
import argparse
import time

import joblib

MODEL_PATH = "models/baseline_logreg.joblib"


def main():
    ap = argparse.ArgumentParser(description="Classify one Amazon review as positive or negative.")
    ap.add_argument("review", help="review text (put it in quotes)")
    ap.add_argument("--title", default="", help="optional review title")
    args = ap.parse_args()

    model = joblib.load(MODEL_PATH)
    text = f"{args.title} {args.review}".strip()   # same input format as in training

    t0 = time.perf_counter()
    proba_pos = model.predict_proba([text])[0][1]  # probability of class 1 (positive)
    ms = (time.perf_counter() - t0) * 1000

    label = "positive" if proba_pos >= 0.5 else "negative"
    confidence = proba_pos if label == "positive" else 1 - proba_pos
    print(f"Sentiment:  {label}")
    print(f"Confidence: {confidence:.1%}")
    print(f"Time:       {ms:.1f} ms")


if __name__ == "__main__":
    main()
