"""Shared CPU/GPU Phi-3 inference and resource measurement."""
import hashlib
import json
import os
import platform
import subprocess
import re
import threading
import time
from pathlib import Path

import pandas as pd
import psutil
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

SAMPLES = Path("data/samples")
MANIFEST_HASH = "cc05d923b822b7461f0e051786e7ba98827ff6de3eb4bbc112868b7103bc81f9"

def load_reviews(split, limit):
    if limit <= 0 or limit % 2:
        raise ValueError("Choose a positive even sample size.")
    name = "pilot_train.csv" if split == "pilot" else "shared_test_ranked.csv"
    df = pd.read_csv(SAMPLES / name, keep_default_na=False).sort_values("sample_rank")
    if split == "test":
        manifest = SAMPLES / "shared_test_ids.csv"
        # Compare parsed rows; line endings can change on Windows.
        ids = pd.read_csv(manifest).sort_values("sample_rank")
        cols = ["sample_rank", "review_id", "label"]
        if not df[cols].reset_index(drop=True).equals(ids[cols].reset_index(drop=True)):
            raise ValueError("Shared review manifest mismatch")
    if limit > len(df) or df.review_id.duplicated().any():
        raise ValueError("Invalid sample size or duplicate IDs")
    df = df.head(limit)
    if df.label.value_counts().to_dict() != {0: limit // 2, 1: limit // 2}:
        raise ValueError("Expected balanced ranked prefix")
    return df

def messages(row, examples=None):
    instruction = "Classify the sentiment of the Amazon product review. Reply with exactly one word: positive or negative."
    result = [{"role": "system", "content": instruction}]
    if examples is not None:
        for ex in examples.itertuples(index=False):
            result.extend([{"role": "user", "content": review_text(ex)},
                           {"role": "assistant", "content": "positive" if ex.label == 1 else "negative"}])
    result.append({"role": "user", "content": review_text(row)})
    return result

def review_text(row):
    return (str(row.title) + "\n" + str(row.content)).strip()

def parse_label(raw):
    match = re.match(r"^\s*(positive|negative)\b", raw, flags=re.IGNORECASE)
    return {"positive": 1, "negative": 0}[match.group(1).lower()] if match else -1

class PeakRSS:
    def __init__(self):
        self.peak = 0
        self.stop = threading.Event()
        self.process = psutil.Process()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            self.stop.wait(0.02)

    def __enter__(self):
        self.peak = self.process.memory_info().rss
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop.set()
        self.thread.join()

def run(model, quant, limit, split, mode, threads, output, context=4096, device="cpu"):
    from llama_cpp import llama_supports_gpu_offload
    if device not in ("cpu", "gpu"):
        raise ValueError("Invalid device")
    if device == "gpu" and not llama_supports_gpu_offload():
        raise RuntimeError("GPU-enabled llama-cpp-python required")
    gpu_info = None
    if device == "gpu":
        gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True).strip()
    from llama_cpp import Llama
    df = load_reviews(split, limit)
    if mode == "few" and split != "test":
        raise ValueError("Few-shot evaluation uses test reviews; examples come from pilot training.")
    examples = load_reviews("pilot", 2) if mode == "few" else None
    model = Path(model)
    if not model.is_file():
        raise FileNotFoundError(model)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with PeakRSS() as memory:
        start = time.perf_counter()
        cpu = time.process_time()
        llm = Llama(model_path=str(model), n_gpu_layers=-1 if device == "gpu" else 0, n_threads=threads,
                    n_ctx=context, seed=123, verbose=False)
        if not llm.metadata.get("tokenizer.chat_template"):
            llm.close()
            raise ValueError("GGUF is missing its chat template; refusing an incorrect fallback format")
        load_wall = time.perf_counter() - start
        load_cpu = time.process_time() - cpu
        with PeakRSS() as inference_memory:
            start = time.perf_counter()
            cpu = time.process_time()
            for row in df.itertuples(index=False):
                t = time.perf_counter()
                c = time.process_time()
                response = llm.create_chat_completion(messages=messages(row, examples),
                                                       temperature=0.0, max_tokens=8)
                raw = response["choices"][0]["message"]["content"] or ""
                records.append({"sample_rank": int(row.sample_rank), "review_id": row.review_id,
                                "label": int(row.label), "prediction": parse_label(raw),
                                "raw_output": raw, "wall_seconds": time.perf_counter()-t,
                                "cpu_seconds": time.process_time()-c})
                if len(records) % 10 == 0:
                    print(f"{quant} {mode}: {len(records)}/{len(df)}", flush=True)
            wall = time.perf_counter() - start
            cpu_seconds = time.process_time() - cpu
    pred = pd.DataFrame(records)
    pred.to_csv(output, index=False)
    p, r, f, _ = precision_recall_fscore_support(pred.label, pred.prediction,
                                                 labels=[0,1], average="macro", zero_division=0)
    metrics = dict(model="Phi-3-mini-4k-instruct", quantization=quant, model_file=model.name,
                   model_bytes=model.stat().st_size, split=split, prompt_mode=mode, n=len(df),
                   seed=123, threads=threads, context=context, max_tokens=8,
                   device=device, gpu_info=gpu_info,
                   accuracy=float(accuracy_score(pred.label, pred.prediction)),
                   precision_macro=float(p), recall_macro=float(r), f1_macro=float(f),
                   invalid_count=int((pred.prediction == -1).sum()),
                   load_wall_seconds=load_wall, load_cpu_seconds=load_cpu,
                   inference_wall_seconds=wall, inference_cpu_seconds=cpu_seconds,
                   peak_rss_mib=memory.peak/2**20, inference_peak_rss_mib=inference_memory.peak/2**20,
                   reviews_per_second=len(df)/wall,
                   estimated_400k_hours=400000*wall/len(df)/3600,
                   platform=platform.platform(), processor=platform.processor(),
                   logical_cores=os.cpu_count(), system_ram_bytes=psutil.virtual_memory().total,
                   sample_ids_sha256=hashlib.sha256("\n".join(df.review_id).encode()).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    llm.close()
    return metrics
