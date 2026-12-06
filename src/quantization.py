"""Run quantizations in separate fresh processes for comparable peak RSS."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--q4", required=True)
    p.add_argument("--q8", required=True)
    p.add_argument("--sizes", nargs="+", type=int, default=[20])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--split", choices=["pilot", "test"], default="pilot")
    p.add_argument("--mode", choices=["zero", "few"], default="zero")
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    a = p.parse_args()
    results = []
    root = Path("results/eman") if a.device == "cpu" else Path("results/eman/gpu")
    root.mkdir(parents=True, exist_ok=True)
    for n in a.sizes:
        for quant, model in [("Q4_K_M", a.q4), ("Q8_0", a.q8)]:
            out = root / f"{a.split}_{a.mode}_{n}_{quant}.csv"
            subprocess.run([sys.executable, "src/phi3.py", "--model", model,
                            "--quant", quant, "--limit", str(n), "--threads", str(a.threads),
                            "--device", a.device, "--split", a.split, "--mode", a.mode, "--output", str(out)], check=True)
            results.append(json.loads(out.with_suffix(".json").read_text(encoding="utf-8")))
            pd.DataFrame(results).to_csv(root / f"comparison_{a.split}_{a.mode}.csv", index=False)

if __name__ == "__main__":
    main()
