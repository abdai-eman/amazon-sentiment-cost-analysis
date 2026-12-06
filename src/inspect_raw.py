"""Inspects the raw Amazon Polarity Parquet files before cleaning.

command to use in IDE terminal (from root folder, .Venv active)
    python src/inspect_raw.py"""
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

RAW_DIR = Path("data/raw")
LOG_PATH = Path("logs/inspect_raw.txt")
SPLITS = ["train", "test"]



"""outputs to the console and a log file"""
class Tee:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()

"""formating: all uppercase to lowercase, all whitespaces, tabs and new lines into a single one '  ' => ' ' """
def normalise(s: pd.Series) -> pd.Series:
    return s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()

"""create a 64-bit integer hash for each rows.
'index=False' to prevent index position from affecting the hash value."""
def text_hash(df: pd.DataFrame, cols) -> pd.Series:
    return pd.util.hash_pandas_object(df[cols].astype(str), index=False)


def inspect_split(name: str) -> dict:
    path = RAW_DIR / f"{name}.parquet"
    print(f"\n{'=' * 60}\nSPLIT: {name}  ({path})\n{'=' * 60}")
    meta = pq.ParquetFile(path)
    print(f"File size: {path.stat().st_size / 1e6:,.1f} MB")
    print(f"Row groups: {meta.num_row_groups}")
    print(f"Schema:\n{meta.schema_arrow}")

    df = pd.read_parquet(path)
    n = len(df)
    print(f"\nRows: {n:,}")
    print(f"Columns: {list(df.columns)}")

    print("\nLabel counts (0 = negative, 1 = positive):")
    print(df["label"].value_counts().sort_index().to_string())

    print("\nNull values per column:")
    print(df.isna().sum().to_string())

    for col in ["title", "content"]:
        s = df[col].fillna("")
        empty = (s.str.strip() == "").sum()
        print(f"Empty/whitespace-only {col}: {empty:,}")

    lengths = df["content"].fillna("").str.len()
    print("\nContent length (characters):")
    print(lengths.describe(percentiles=[0.5, 0.9, 0.99]).round(1).to_string())

    """exact dups"""
    h_full = text_hash(df, ["title", "content", "label"])
    h_text = text_hash(df, ["title", "content"])
    h_content = text_hash(df, ["content"])
    print("\nDuplicates (rows beyond the first occurrence):")
    print(f"  Exact (title + content + label): {h_full.duplicated().sum():,}")
    print(f"  Exact (title + content):         {h_text.duplicated().sum():,}")
    print(f"  Exact (content only):            {h_content.duplicated().sum():,}")

    """same title and content but different labels"""
    tmp = pd.DataFrame({"h": h_text.values, "label": df["label"].values})
    conflicting = tmp.groupby("h")["label"].nunique()
    n_conf = int((conflicting > 1).sum())
    print(f"  Title+content groups with conflicting labels: {n_conf:,}")

    """almost dups (case or white space insensitive)"""
    norm = normalise(df["content"].fillna(""))
    h_norm = pd.util.hash_pandas_object(norm, index=False)
    print(f"  Normalised content duplicates:   {h_norm.duplicated().sum():,}")

    return {"n": n, "h_text": set(h_text.values), "h_norm": set(h_norm.values)}


def main():
    sys.stdout = Tee(LOG_PATH)
    t0 = time.perf_counter()
    print(f"pandas {pd.__version__}")
    results = {s: inspect_split(s) for s in SPLITS}

    print(f"\n{'=' * 60}\nCROSS-SPLIT LEAKAGE CHECK (train vs test)\n{'=' * 60}")
    overlap_text = results["train"]["h_text"] & results["test"]["h_text"]
    overlap_norm = results["train"]["h_norm"] & results["test"]["h_norm"]
    print(f"Distinct test title+content also in train:        {len(overlap_text):,}")
    print(f"Distinct test normalised content also in train:  {len(overlap_norm):,}")

    print(f"\nTotal inspection time: {time.perf_counter() - t0:,.1f} s")
    print(f"Log written to {LOG_PATH}")


if __name__ == "__main__":
    main()
