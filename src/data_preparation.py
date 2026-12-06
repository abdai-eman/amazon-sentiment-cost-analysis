"""
data_preparation.py - Clean Amazon Polarity with Dask and lock the shared test sample.

Pipeline
--------
1. Read raw Parquet splits lazily with Dask (data/raw/{train,test}.parquet).
2. Assign stable review IDs from the ORIGINAL row position, before any
   filtering: train_0000000 ... train_3599999, test_000000 ... test_399999.
3. Clean text: Unicode NFC normalisation, collapse all whitespace (newlines,
   tabs, repeated spaces) to one space, strip. Case and punctuation are kept,
   because LLM prompts need the original text; each model applies its own
   further preprocessing (e.g. TF-IDF lower-casing).
4. Duplicate removal (within each split), on normalised review content
   (lower-cased, whitespace-collapsed):
   - groups whose copies carry different labels are dropped entirely
     (ambiguous ground truth);
   - otherwise the copy with the lowest original row index is kept
     (deterministic, independent of Dask partitioning).
5. Leakage prevention: train rows whose normalised content also occurs in the
   cleaned test split are removed from TRAIN, so the test split stays intact
   as the evaluation reference.
6. Write cleaned splits to data/processed/{train,test}/ (Parquet, PyArrow).
7. Shared test sample (seed 123): a stratified, ranked list of the cleaned
   test reviews. Any prefix of even length is label-balanced, and smaller
   samples are subsets of larger ones, so the final size (2,000-5,000) can
   be chosen after the CPU pilot without changing which reviews are used.
8. Pilot sample (seed 123) drawn from cleaned TRAIN, for prompt testing and
   speed pilots, so the test sample is never used for tuning.

Usage (project root, .venv active):
    python src/data_preparation.py
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow

SEED = 123
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
SAMPLE_DIR = Path("data/samples")
LOG_DIR = Path("logs")
RANKED_SIZE = 5_000      # upper end of the agreed 2,000-5,000 range
PILOT_SIZE = 200         # reviews for prompt/speed pilots (from train)
ID_WIDTH = {"train": 7, "test": 6}


# --------------------------------------------------------------------------
# Partition-level helpers (run on pandas DataFrames inside Dask)
# --------------------------------------------------------------------------
def clean_text(s: pd.Series) -> pd.Series:
    return (s.fillna("").astype(str)
             .str.normalize("NFC")
             .str.replace(r"\s+", " ", regex=True)
             .str.strip())


def content_key(s: pd.Series) -> pd.Series:
    """Deterministic 64-bit hash of lower-cased, whitespace-collapsed content."""
    norm = s.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    return pd.util.hash_pandas_object(norm, index=False).astype("uint64")


def clean_partition(df: pd.DataFrame, split: str, offset: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["row_idx"] = np.arange(offset, offset + len(df), dtype="int64")
    out["review_id"] = split + "_" + out["row_idx"].astype(str).str.zfill(ID_WIDTH[split])
    out["label"] = df["label"].astype("int8")
    out["title"] = clean_text(df["title"])
    out["content"] = clean_text(df["content"])
    out["content_hash"] = content_key(out["content"]).values
    return out


META = pd.DataFrame({
    "row_idx": pd.Series(dtype="int64"),
    "review_id": pd.Series(dtype="object"),
    "label": pd.Series(dtype="int8"),
    "title": pd.Series(dtype="object"),
    "content": pd.Series(dtype="object"),
    "content_hash": pd.Series(dtype="uint64"),
})


def load_clean(split: str) -> dd.DataFrame:
    raw = dd.read_parquet(RAW_DIR / f"{split}.parquet", split_row_groups=True)  # 1 partition per row group
    # Partition lengths -> global offsets, so IDs follow the original row order.
    lengths = raw.map_partitions(len).compute().tolist()
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]]).tolist()
    parts = [dask.delayed(clean_partition)(raw.get_partition(i), split, off)
             for i, off in enumerate(offsets)]
    return dd.from_delayed(parts, meta=META, verify_meta=False)


def deduplicate(ddf: dd.DataFrame):
    """Return (deduplicated ddf, stats). Deterministic: keep lowest row_idx."""
    first_idx, n_labels, n_rows = dask.compute(
        ddf.groupby("content_hash")["row_idx"].min(),
        ddf.groupby("content_hash")["label"].nunique(),
        ddf.shape[0],
    )
    conflict = n_labels[n_labels > 1].index
    keep_idx = first_idx.drop(conflict).to_numpy()
    out = ddf[ddf["row_idx"].isin(keep_idx)]
    stats = {
        "rows_before": int(n_rows),
        "distinct_content": int(len(first_idx)),
        "conflicting_label_groups": int(len(conflict)),
        "kept_after_dedup": int(len(keep_idx)),
    }
    stats["removed_by_dedup"] = stats["rows_before"] - stats["kept_after_dedup"]
    return out, stats


def write_split(ddf: dd.DataFrame, name: str) -> int:
    path = OUT_DIR / name
    ddf = ddf.drop(columns=["content_hash"])
    ddf.to_parquet(path, engine="pyarrow", write_index=False, overwrite=True)
    return int(dd.read_parquet(path).shape[0].compute())


def ranked_stratified(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Shuffle each label separately (seed), then interleave 0,1,0,1,...
    so every even-length prefix is exactly balanced."""
    rng = np.random.default_rng(seed)
    df = df.sort_values("row_idx").reset_index(drop=True)
    per_class = []
    for lab in (0, 1):
        idx = df.index[df["label"] == lab].to_numpy()
        per_class.append(rng.permutation(idx)[: n // 2])
    order = np.empty(2 * (n // 2), dtype="int64")
    order[0::2], order[1::2] = per_class[0], per_class[1]
    out = df.loc[order].reset_index(drop=True)
    out.insert(0, "sample_rank", np.arange(1, len(out) + 1))
    return out


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    t0 = time.perf_counter()
    for d in (OUT_DIR, SAMPLE_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "pandas": pd.__version__, "dask": dask.__version__,
        "pyarrow": pyarrow.__version__, "numpy": np.__version__, "seed": SEED,
    }
    print("Environment:", env)
    stats = {"environment": env}

    # --- Clean and deduplicate test first (needed for leakage filter) ---
    print("\n[1/5] Cleaning + deduplicating TEST ...")
    test, s = deduplicate(load_clean("test"))
    stats["test"] = s
    print("   ", s)

    print("[2/5] Cleaning + deduplicating TRAIN ...")
    train, s = deduplicate(load_clean("train"))
    stats["train"] = s
    print("   ", s)

    print("[3/5] Removing train rows whose content appears in test (leakage) ...")
    test_hashes = test["content_hash"].compute().to_numpy()
    leak_mask = train["content_hash"].isin(test_hashes)
    n_leak = int(leak_mask.sum().compute())
    train = train[~leak_mask]
    stats["train"]["removed_leakage_overlap_with_test"] = n_leak
    print(f"    removed {n_leak:,} train rows")

    print("[4/5] Writing cleaned Parquet ...")
    n_test = write_split(test, "test")
    n_train = write_split(train, "train")
    stats["test"]["final_rows"], stats["train"]["final_rows"] = n_test, n_train
    for name in ("train", "test"):
        lab = dd.read_parquet(OUT_DIR / name, columns=["label"])["label"]
        stats[name]["final_label_counts"] = {
            int(k): int(v) for k, v in lab.value_counts().compute().sort_index().items()}
    print(f"    train: {n_train:,} rows   test: {n_test:,} rows")

    print("[5/5] Creating seed-123 samples ...")
    test_pd = pd.read_parquet(OUT_DIR / "test")
    ranked = ranked_stratified(test_pd, RANKED_SIZE, SEED)
    cols = ["sample_rank", "review_id", "label", "title", "content"]
    ranked[cols].to_csv(SAMPLE_DIR / "shared_test_ranked.csv", index=False, encoding="utf-8")
    ranked[cols].to_parquet(SAMPLE_DIR / "shared_test_ranked.parquet", index=False)
    ids_path = SAMPLE_DIR / "shared_test_ids.csv"
    ranked[["sample_rank", "review_id", "label"]].to_csv(ids_path, index=False)

    train_pd = pd.read_parquet(OUT_DIR / "train", columns=["row_idx", "review_id", "label", "title", "content"])
    pilot = ranked_stratified(train_pd, PILOT_SIZE, SEED)
    pilot[cols].to_csv(SAMPLE_DIR / "pilot_train.csv", index=False, encoding="utf-8")
    del train_pd

    stats["samples"] = {
        "shared_test_ranked_size": len(ranked),
        "shared_test_ids_sha256": sha256_of(ids_path),
        "pilot_train_size": len(pilot),
        "first_5_ids": ranked["review_id"].head(5).tolist(),
    }
    stats["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    with open(LOG_DIR / "data_preparation_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps(stats["samples"], indent=2))
    print(f"\nDone in {stats['runtime_seconds']:,} s. Stats: logs/data_preparation_stats.json")


if __name__ == "__main__":
    main()
