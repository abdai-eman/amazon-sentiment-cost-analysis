import pandas as pd
from sklearn.model_selection import train_test_split
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import json
from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 123

# 1. Load the cleaned training data (a folder of Parquet parts)
df = pd.read_parquet("data/processed/train",
                     columns=["review_id", "label", "title", "content"])
print("Full train set:", df.shape)

# 2. Take a smaller random sample for tuning
df = df.sample(n=300_000, random_state=SEED)

# 3. Combine title and content into one text column
df["text"] = df["title"] + " " + df["content"]

print("Sample:", df.shape)
print(df["label"].value_counts())
print(df["text"].iloc[0][:200])   # first 200 characters of one review

# 4. Hold back 20% of the sample as a validation set (for choosing settings)
X_train, X_val, y_train, y_val = train_test_split(
    df["text"], df["label"],
    test_size=0.2,
    random_state=SEED,
    stratify=df["label"],
)

print("Train:", len(X_train), " Validation:", len(X_val))

# 5. Turn text into TF-IDF numbers
vectorizer = TfidfVectorizer(
    lowercase=True,        # "Great" and "great" count as the same word
    ngram_range=(1, 2),    # single words AND word pairs, e.g. "not good"
    min_df=5,              # ignore words that appear in fewer than 5 reviews
    max_features=200_000,  # keep the 200,000 most useful words/pairs
    sublinear_tf=True,     # a word 10x isn't 10x as important
)

t0 = time.perf_counter()
X_train_vec = vectorizer.fit_transform(X_train)   # learn vocabulary + convert
X_val_vec = vectorizer.transform(X_val)           # only convert
print(f"TF-IDF done in {time.perf_counter() - t0:.1f} s")
print("Train matrix:", X_train_vec.shape, " Validation matrix:", X_val_vec.shape)

# 6. Try several values of C and keep the best one (judged on validation)
best_C, best_f1 = None, -1
for C in [0.25, 0.5, 1, 2, 4, 8]:
    model = LogisticRegression(C=C, solver="liblinear", max_iter=1000)

    t0 = time.perf_counter()
    model.fit(X_train_vec, y_train)          # learn the weights
    train_s = time.perf_counter() - t0

    pred = model.predict(X_val_vec)          # predict on unseen reviews
    acc = accuracy_score(y_val, pred)
    f1 = f1_score(y_val, pred)
    print(f"C={C:<5} accuracy={acc:.4f}  F1={f1:.4f}  train time={train_s:.1f} s")

    if f1 > best_f1:
        best_C, best_f1 = C, f1

print("Best C:", best_C, " validation F1:", round(best_f1, 4))

# 7. Final model: best C, trained on the whole 300k sample
final = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=5,
                              max_features=200_000, sublinear_tf=True)),
    ("logreg", LogisticRegression(C=best_C, solver="liblinear", max_iter=1000)),
])

t0, c0 = time.perf_counter(), time.process_time()
final.fit(df["text"], df["label"])
train_wall = time.perf_counter() - t0
train_cpu = time.process_time() - c0
print(f"Final model trained in {train_wall:.1f} s (CPU {train_cpu:.1f} s)")

# 8. Save the model and the training info
Path("models").mkdir(exist_ok=True)
joblib.dump(final, "models/baseline_logreg.joblib")

Path("results").mkdir(exist_ok=True)
info = {"train_size": len(df), "best_C": best_C,
        "validation_f1": round(best_f1, 4),
        "train_wall_s": round(train_wall, 2), "train_cpu_s": round(train_cpu, 2)}
with open("results/baseline_training.json", "w") as f:
    json.dump(info, f, indent=2)
print("Saved models/baseline_logreg.joblib and results/baseline_training.json")