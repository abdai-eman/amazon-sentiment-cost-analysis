from pathlib import Path
from datasets import load_dataset

out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

ds = load_dataset("fancyzhx/amazon_polarity")   # keeps the original row order
for split in ("train", "test"):
    ds[split].to_parquet(str(out / f"{split}.parquet"))
    print(split, ds[split].num_rows, "rows saved")