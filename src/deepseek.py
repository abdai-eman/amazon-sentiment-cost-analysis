"""
deepseek.py - Zero-shot sentiment classification with DeepSeek R1 1.5B
(deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) and cost measurement.

Measures, separately:
  - model loading time (wall + CPU)
  - inference wall-clock time, process CPU time, peak RAM, reviews/second
and evaluates accuracy, precision, recall, F1 (positive = 1), with invalid
outputs counted as incorrect.

Modes
  think   : normal R1 behaviour; the model reasons in <think>...</think> first.
  nothink : an empty <think></think> block is pre-filled, so the model answers
            directly (much cheaper on CPU).
One untimed warm-up generation runs before timing starts.

Outputs (results/)
  deepseek_<tag>_<mode>_<device>_n<N>_predictions.csv  one row per review,
      written incrementally (safe to interrupt; rerun with --resume)
  deepseek_summary.csv                                  one row per run

Examples (project root, .venv active)
  Pilot:  python src/deepseek.py --input data/samples/pilot_train.csv --n 50 --mode nothink --tag pilot
          python src/deepseek.py --input data/samples/pilot_train.csv --n 10 --mode think --tag pilot
  Final:  python src/deepseek.py --input data/samples/shared_test_ranked.parquet --n 2000 --mode nothink --tag final
"""
import argparse
import csv
import os
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
SEED = 123
RESULTS_DIR = Path("results")

PROMPT = (
    "Classify the sentiment of the following Amazon product review as "
    "positive or negative.\n\n"
    "Title: {title}\n"
    "Review: {content}\n\n"
    "Answer with exactly one word: positive or negative."
)

PRED_FIELDS = ["review_id", "label", "prediction", "valid", "raw_output",
               "n_input_tokens", "n_output_tokens", "wall_s", "cpu_s",
               "peak_ram_mb_so_far"]


# ---------------------------------------------------------------- utilities
def peak_ram_mb() -> float:
    """Peak resident memory of this process in MB (Windows: peak working set)."""
    import psutil
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):                       # Windows
        return mi.peak_wset / 2**20
    import resource                                    # Linux / macOS
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 1024


def parse_output(text: str, mode: str):
    """Return (prediction, valid). prediction: 1 positive, 0 negative, -1 invalid.
    In think mode the answer must come after </think>; a missing </think>
    (reasoning truncated by max_new_tokens) is invalid."""
    if mode == "think":
        if "</think>" not in text:
            return -1, False
        text = text.split("</think>", 1)[1]
    else:
        text = text.split("</think>", 1)[-1]
    words = re.findall(r"\b(positive|negative)\b", text.lower())
    if not words:
        return -1, False
    pred = 1 if words[0] == "positive" else 0
    return pred, True


def compute_metrics(labels, preds) -> dict:
    """Invalid predictions (-1) are replaced by the wrong class, so they count
    as incorrect in every metric."""
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    labels = list(labels)
    scored = [p if p in (0, 1) else 1 - y for y, p in zip(labels, preds)]
    return {
        "accuracy": accuracy_score(labels, scored),
        "precision": precision_score(labels, scored, pos_label=1, zero_division=0),
        "recall": recall_score(labels, scored, pos_label=1, zero_division=0),
        "f1": f1_score(labels, scored, pos_label=1, zero_division=0),
        "invalid_rate": sum(p not in (0, 1) for p in preds) / len(preds),
    }


def build_prompt(tokenizer, title: str, content: str, mode: str) -> str:
    messages = [{"role": "user", "content": PROMPT.format(title=title, content=content)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if mode == "nothink":
        # Recent R1 templates already end with "<think>\n"; close it immediately.
        if prompt.rstrip().endswith("<think>"):
            prompt = prompt.rstrip() + "\n\n</think>\n\n"
        else:
            prompt += "<think>\n\n</think>\n\n"
    return prompt


def load_input(path: str, n: int) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, keep_default_na=False)
    if "sample_rank" in df.columns:
        df = df.sort_values("sample_rank")
    df = df.head(n).reset_index(drop=True)
    df["title"] = df["title"].fillna("").astype(str)
    df["content"] = df["content"].fillna("").astype(str)
    return df


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--mode", choices=["think", "nothink"], default="nothink")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="default: 16 (nothink), 1024 (think)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--tag", default="run")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    max_new = args.max_new_tokens or (16 if args.mode == "nothink" else 1024)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_input(args.input, args.n)
    run_name = f"deepseek_{args.tag}_{args.mode}_{args.device}_n{len(df)}"
    pred_path = RESULTS_DIR / f"{run_name}_predictions.csv"

    done = set()
    if args.resume and pred_path.exists():
        done = set(pd.read_csv(pred_path)["review_id"])
        print(f"Resuming: {len(done)} reviews already done")
    elif pred_path.exists():
        sys.exit(f"{pred_path} exists. Use --resume to continue or delete it.")

    # ---- loading (timed separately) ----
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32 if args.device == "cpu" else torch.float16)
    model.to(args.device).eval()
    load_wall, load_cpu = time.perf_counter() - t_wall, time.process_time() - t_cpu
    revision = getattr(model.config, "_commit_hash", None)
    if not revision:
        try:  # snapshot folder name in the HF cache is the commit hash
            from huggingface_hub import snapshot_download
            revision = Path(snapshot_download(MODEL_ID, local_files_only=True)).name
        except Exception:
            revision = "unknown"
    print(f"Loaded {MODEL_ID} (rev {revision}) on {args.device} in {load_wall:.1f}s; "
          f"threads={torch.get_num_threads()}; peak RAM {peak_ram_mb():,.0f} MB")

    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- untimed warm-up (excluded from all measurements) ----
    gen_kwargs = dict(max_new_tokens=max_new, do_sample=False, temperature=None,
                      top_p=None, top_k=None, pad_token_id=tokenizer.eos_token_id)
    warm = tokenizer(build_prompt(tokenizer, "Warm-up", "This is a warm-up review.", "nothink"),
                     return_tensors="pt", add_special_tokens=False).to(args.device)
    with torch.inference_mode():
        model.generate(**warm, **{**gen_kwargs, "max_new_tokens": 4})

    # ---- inference ----
    new_file = not pred_path.exists()
    with open(pred_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PRED_FIELDS)
        if new_file:
            writer.writeheader()
        todo = df[~df["review_id"].isin(done)]
        for i, row in enumerate(todo.itertuples(index=False), 1):
            prompt = build_prompt(tokenizer, row.title, row.content, args.mode)
            enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(args.device)
            w0, c0 = time.perf_counter(), time.process_time()
            with torch.inference_mode():
                out = model.generate(**enc, **gen_kwargs)
            if args.device == "cuda":
                torch.cuda.synchronize()
            wall, cpu = time.perf_counter() - w0, time.process_time() - c0
            gen = out[0, enc["input_ids"].shape[1]:]
            text = tokenizer.decode(gen, skip_special_tokens=True)
            pred, valid = parse_output(text, args.mode)
            writer.writerow({
                "review_id": row.review_id, "label": int(row.label), "prediction": pred,
                "valid": valid, "raw_output": text.replace("\n", "\\n"),
                "n_input_tokens": enc["input_ids"].shape[1], "n_output_tokens": len(gen),
                "wall_s": round(wall, 4), "cpu_s": round(cpu, 4),
                "peak_ram_mb_so_far": round(peak_ram_mb(), 1),
            })
            f.flush()
            print(f"  {len(done) + i}/{len(df)}  {wall:.2f}s, {len(gen)} tokens, pred={pred}, label={int(row.label)}")

    # ---- summary (from all rows, so resumed runs are complete) ----
    res = pd.read_csv(pred_path)
    m = compute_metrics(res["label"], res["prediction"])
    infer_wall, infer_cpu = res["wall_s"].sum(), res["cpu_s"].sum()
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": MODEL_ID, "revision": revision, "run": run_name, "input": args.input,
        "n": len(res), "mode": args.mode, "device": args.device, "dtype": str(model.dtype),
        "threads": torch.get_num_threads(), "max_new_tokens": max_new, "decoding": "greedy",
        **{k: round(v, 4) for k, v in m.items()},
        "load_wall_s": round(load_wall, 2), "load_cpu_s": round(load_cpu, 2),
        "inference_wall_s": round(infer_wall, 2), "inference_cpu_s": round(infer_cpu, 2),
        "reviews_per_s": round(len(res) / infer_wall, 4),
        "mean_s_per_review": round(infer_wall / len(res), 3),
        "mean_output_tokens": round(res["n_output_tokens"].mean(), 1),
        "peak_ram_mb": round(max(res["peak_ram_mb_so_far"].max(), peak_ram_mb()), 1),
        "peak_vram_mb": (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                         if args.device == "cuda" else None),
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "cpu": platform.processor(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
    }
    summ_path = RESULTS_DIR / "deepseek_summary.csv"
    new_row = pd.DataFrame([summary])
    if summ_path.exists():  # concat (not append) so new columns stay aligned
        new_row = pd.concat([pd.read_csv(summ_path), new_row], ignore_index=True)
    new_row.to_csv(summ_path, index=False)
    print("\nSUMMARY")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nPredictions: {pred_path}\nSummary appended to: {summ_path}")


if __name__ == "__main__":
    main()
