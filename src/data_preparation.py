"""cleans Amazon Polarity dataset with Dask and locks the shared test sample."""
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
"""agreed size ceiling: 5000"""
RANKED_SIZE = 5_000
PILOT_SIZE = 200
ID_WIDTH = {"train": 7, "test": 6}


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
    raw = dd.read_parquet(RAW_DIR / f"{split}.parquet")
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
