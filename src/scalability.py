"""
scalability.py - Dask vs Pandas scalability benchmark on Amazon Polarity.

Workload (identical for every engine; mirrors data_preparation.py):
  read Parquet (label, title, content) -> clean content (NFC, collapse
  whitespace, strip) -> 64-bit hash of normalised content -> count duplicate
  rows, label counts and mean content length.
Results are compared across engines as a correctness check.

Engines
  pandas          : single process, everything in memory
  dask-threads    : Dask, threaded scheduler (shared memory; limited by the GIL
                    for Python string operations)
  dask-processes  : Dask, multiprocessing scheduler (one process per core)

Method
  - Input sizes are prefixes of raw train (default 250k ... 3.6M rows), written
    once to data/scalability/ with 100k-row row groups (untimed).
  - Every measurement runs in a FRESH subprocess, so peak RAM is not polluted
    by previous runs. The parent samples RSS and CPU time of the whole process
    tree (worker + Dask child processes) every 50 ms.
  - Order of (engine, size) is shuffled within each repeat (seed 123) to avoid
    systematic drift (thermal, caching). The first run of each configuration
    is NOT discarded; use --repeats >= 3 and report median and spread.
  - A run that exceeds --timeout or fails (e.g. out of memory) is recorded as
    a failure, which is itself a scalability result.

Usage (project root, .venv active)
  python src/scalability.py                       # full benchmark
  python src/scalability.py --sizes 100000 200000 --repeats 1   # quick test
Outputs
  results/scalability_raw.csv      one row per run
  results/scalability_summary.csv  median/min/max per engine and size
  figures/scalability_time.png, figures/scalability_ram.png
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

RAW_TRAIN = Path("data/raw/train.parquet")
SUBSET_DIR = Path("data/scalability")
RESULTS_DIR = Path("results")
FIG_DIR = Path("figures")
SEED = 123
ENGINES = ["pandas", "dask-threads", "dask-processes"]
DEFAULT_SIZES = [250_000, 500_000, 1_000_000, 2_000_000, 3_600_000]


# ------------------------------------------------------------------ workload
def clean_and_hash(df):
    import pandas as pd
    content = (df["content"].fillna("").astype(str).str.normalize("NFC")
               .str.replace(r"\s+", " ", regex=True).str.strip())
    norm = content.str.lower()
    out = pd.DataFrame({
        "label": df["label"].values,
        "length": content.str.len().values,
        "h": pd.util.hash_pandas_object(norm, index=False).values,
    })
    return out


def run_pandas(path):
    import pandas as pd
    df = pd.read_parquet(path, columns=["label", "title", "content"])
    r = clean_and_hash(df)
    return {
        "rows": int(len(r)),
        "duplicate_rows": int(len(r) - r["h"].nunique()),
        "label_1": int((r["label"] == 1).sum()),
        "mean_length": round(float(r["length"].mean()), 4),
    }


def run_dask(path, scheduler, workers):
    import dask
    import dask.dataframe as dd
    import pandas as pd
    ddf = dd.read_parquet(path, columns=["label", "title", "content"],
                          split_row_groups=True)  # one partition per 100k-row group
    meta = pd.DataFrame({"label": pd.Series(dtype="int64"),
                         "length": pd.Series(dtype="int64"),
                         "h": pd.Series(dtype="uint64")})
    r = ddf.map_partitions(clean_and_hash, meta=meta)
    with dask.config.set(scheduler=scheduler, num_workers=workers):
        rows, uniq, pos, mean_len = dask.compute(
            r.shape[0], r["h"].nunique(), (r["label"] == 1).sum(), r["length"].mean())
    return {
        "rows": int(rows), "duplicate_rows": int(rows - uniq),
        "label_1": int(pos), "mean_length": round(float(mean_len), 4),
    }


def worker(engine, path, workers):
    """Runs inside a fresh subprocess; prints one JSON line."""
    t0, c0 = time.perf_counter(), time.process_time()
    if engine == "pandas":
        res = run_pandas(path)
    elif engine == "dask-threads":
        res = run_dask(path, "threads", workers)
    else:
        res = run_dask(path, "processes", workers)
    res["worker_wall_s"] = time.perf_counter() - t0
    if engine != "pandas":
        import dask.dataframe as dd
        res["npartitions"] = dd.read_parquet(path, split_row_groups=True).npartitions
    res["worker_own_cpu_s"] = time.process_time() - c0
    try:
        import psutil
        mi = psutil.Process().memory_info()
        res["worker_own_peak_mb"] = getattr(mi, "peak_wset", 0) / 2**20 or None
    except Exception:
        res["worker_own_peak_mb"] = None
    print("RESULT " + json.dumps(res), flush=True)


# --------------------------------------------------------------- orchestrator
def make_subsets(sizes):
    import pyarrow.parquet as pq
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    pf = None
    for n in sizes:
        out = SUBSET_DIR / f"train_{n}.parquet"
        if out.exists():
            continue
        pf = pf or pq.ParquetFile(RAW_TRAIN)
        n_total = pf.metadata.num_rows
        if n > n_total:
            sys.exit(f"Size {n} > {n_total} rows available")
        table = pq.read_table(RAW_TRAIN, columns=["label", "title", "content"]).slice(0, n)
        pq.write_table(table, out, row_group_size=100_000)
        print(f"  wrote {out} ({n:,} rows)")
        del table


def measure(engine, size, workers, timeout):
    import psutil
    path = SUBSET_DIR / f"train_{size}.parquet"
    cmd = [sys.executable, __file__, "--worker", engine, "--path", str(path),
           "--workers", str(workers)]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ps = psutil.Process(proc.pid)
    peak_rss, cpu_by_pid = 0, {}
    status = "ok"
    while proc.poll() is None:
        try:
            tree = [ps] + ps.children(recursive=True)
            rss = 0
            for p in tree:
                try:
                    rss += p.memory_info().rss
                    ct = p.cpu_times()
                    cpu_by_pid[p.pid] = ct.user + ct.system
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            peak_rss = max(peak_rss, rss)
        except psutil.NoSuchProcess:
            break
        if time.perf_counter() - t0 > timeout:
            for p in [ps] + ps.children(recursive=True):
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            status = "timeout"
            break
        time.sleep(0.05)
    out, err = proc.communicate()
    wall = time.perf_counter() - t0
    res = {}
    for line in out.splitlines():
        if line.startswith("RESULT "):
            res = json.loads(line[7:])
    if status == "ok" and (proc.returncode != 0 or not res):
        status = "failed"
        print(err[-1500:])
    peak_mb = peak_rss / 2**20
    if res.get("worker_own_peak_mb"):
        peak_mb = max(peak_mb, res["worker_own_peak_mb"])
    return {
        "engine": engine, "rows_requested": size, "status": status,
        "wall_s": round(res.get("worker_wall_s", wall), 3),
        "process_wall_s": round(wall, 3),  # includes interpreter/import start-up
        "cpu_s": round(sum(cpu_by_pid.values()), 3),
        "peak_ram_mb": round(peak_mb, 1),
        **{k: res.get(k) for k in ("rows", "duplicate_rows", "label_1", "mean_length", "npartitions")},
    }


def summarise_and_plot(raw):
    import pandas as pd
    ok = raw[raw["status"] == "ok"]
    summ = (ok.groupby(["engine", "rows_requested"])
              .agg(runs=("wall_s", "size"),
                   wall_median_s=("wall_s", "median"), wall_min_s=("wall_s", "min"),
                   wall_max_s=("wall_s", "max"), cpu_median_s=("cpu_s", "median"),
                   ram_median_mb=("peak_ram_mb", "median"), ram_max_mb=("peak_ram_mb", "max"))
              .reset_index())
    summ["rows_per_s"] = (summ["rows_requested"] / summ["wall_median_s"]).round(0)
    fails = raw[raw["status"] != "ok"].groupby(["engine", "rows_requested"]).size()
    summ.to_csv(RESULTS_DIR / "scalability_summary.csv", index=False)
    print("\n" + summ.to_string(index=False))
    if len(fails):
        print("\nFailed/timed-out runs:\n" + fails.to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(exist_ok=True)
    for col, lo, hi, ylabel, fname in [
        ("wall_median_s", "wall_min_s", "wall_max_s", "Wall-clock time (s)", "scalability_time.png"),
        ("ram_median_mb", None, None, "Peak RAM (MB)", "scalability_ram.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for eng in ENGINES:
            d = summ[summ["engine"] == eng].sort_values("rows_requested")
            if d.empty:
                continue
            x = d["rows_requested"] / 1e6
            ax.plot(x, d[col], marker="o", label=eng)
            if lo:
                ax.fill_between(x, d[lo], d[hi], alpha=0.15)
        ax.set_xlabel("Rows (millions)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel.split(' (')[0]}: Pandas vs Dask (median of runs)")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname, dpi=150)
        plt.close(fig)
    print(f"\nFigures: {FIG_DIR / 'scalability_time.png'}, {FIG_DIR / 'scalability_ram.png'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    ap.add_argument("--engines", nargs="+", choices=ENGINES, default=ENGINES)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--timeout", type=int, default=900, help="seconds per run")
    ap.add_argument("--worker", choices=ENGINES, help=argparse.SUPPRESS)
    ap.add_argument("--path", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        worker(args.worker, args.path, args.workers)
        return

    import dask
    import pandas as pd
    import psutil
    RESULTS_DIR.mkdir(exist_ok=True)
    env = {"platform": platform.platform(), "cpu": platform.processor(),
           "logical_cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 2),
           "python": platform.python_version(), "pandas": pd.__version__,
           "dask": dask.__version__, "dask_workers": args.workers, "seed": SEED}
    print("Environment:", env)
    (RESULTS_DIR / "scalability_environment.json").write_text(json.dumps(env, indent=2))

    print("Preparing input subsets (untimed) ...")
    make_subsets(args.sizes)

    rng = random.Random(SEED)
    rows = []
    raw_path = RESULTS_DIR / "scalability_raw.csv"
    total = args.repeats * len(args.sizes) * len(args.engines)
    k = 0
    for rep in range(1, args.repeats + 1):
        configs = [(e, s) for s in args.sizes for e in args.engines]
        rng.shuffle(configs)
        for engine, size in configs:
            k += 1
            r = measure(engine, size, args.workers, args.timeout)
            r["repeat"] = rep
            rows.append(r)
            pd.DataFrame(rows).to_csv(raw_path, index=False)  # save after every run
            print(f"[{k}/{total}] rep {rep} {engine:15s} {size:>9,} rows: {r['status']}, "
                  f"{r['wall_s']:.1f}s, CPU {r['cpu_s']:.1f}s, peak {r['peak_ram_mb']:,.0f} MB")

    raw = pd.DataFrame(rows)
    # Correctness: every engine must give identical results per size
    ok = raw[raw["status"] == "ok"]
    check = ok.groupby("rows_requested")[["rows", "duplicate_rows", "label_1", "mean_length"]].nunique()
    consistent = bool((check <= 1).all().all())
    print(f"\nCorrectness check (identical results across engines/repeats): {'PASS' if consistent else 'FAIL'}")
    if not consistent:
        print(check)
    summarise_and_plot(raw)
    print(f"Raw results: {raw_path}")


if __name__ == "__main__":
    main()
