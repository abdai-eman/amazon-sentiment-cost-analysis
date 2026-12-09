"""Prompt-aligned, resumable Phi-3 zero-shot benchmark; legacy runs unchanged."""
import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from llm_inference import load_reviews, PeakRSS

PROMPT = ("Classify the sentiment of the following Amazon product review as "
          "positive or negative.\n\nTitle: {title}\nReview: {content}\n\n"
          "Answer with exactly one word: positive or negative.")
REFERENCE = "416cdeaeed5d6ac0e84bbf9e502a7424469e4415"

def parse(raw):
    words = re.findall(r"\b(positive|negative)\b", raw.split("</think>", 1)[-1].lower())
    return int(words[0] == "positive") if words else -1

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--quant", required=True)
    p.add_argument("--limit", type=int, default=2000)
    p.add_argument("--split", choices=["pilot", "test"], default="test")
    p.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    from llama_cpp import Llama, llama_supports_gpu_offload
    import subprocess
    if a.device == "gpu" and not llama_supports_gpu_offload():
        raise RuntimeError("CUDA-enabled llama-cpp-python required")
    df = load_reviews(a.split, a.limit)
    model = Path(a.model)
    out = Path(a.output)
    if out.suffix != ".csv" or "aligned" not in out.stem:
        raise ValueError("Use a new CSV filename containing aligned")
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = out.with_suffix(".jsonl")
    configfile = out.with_suffix(".config.json")
    config = dict(reference=REFERENCE, prompt=PROMPT, model=model.name,
                  model_bytes=model.stat().st_size, quant=a.quant, device=a.device,
                  threads=a.threads, split=a.split, n=a.limit, seed=123,
                  context=4096, max_tokens=16, sample_ids_sha256=hashlib.sha256(
                      "\n".join(df.review_id).encode()).hexdigest())
    records = []
    if configfile.exists():
        if not a.resume or json.loads(configfile.read_text()) != config:
            raise ValueError("Existing run: use --resume with identical settings")
        if checkpoint.exists():
            lines = checkpoint.read_text().splitlines()
            for i, line in enumerate(lines):
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    if i != len(lines)-1:
                        raise
                    checkpoint.write_text("".join(json.dumps(r)+"\n" for r in records))
    else:
        if checkpoint.exists() or out.exists() or out.with_suffix(".json").exists():
            raise ValueError("Refusing to overwrite existing results")
        configfile.write_text(json.dumps(config, indent=2))
    if len(records) > len(df) or any(
        r["review_id"] != row.review_id or r["label"] != int(row.label)
        for r, row in zip(records, df.itertuples(index=False))
    ):
        raise ValueError("Checkpoint does not match ranked sample")
    previous = len(records)
    load_wall = 0.0
    peak = None
    if previous < len(df):
        with PeakRSS() as mem:
            t = time.perf_counter()
            llm = Llama(model_path=str(model), n_gpu_layers=-1 if a.device=="gpu" else 0,
                        n_threads=a.threads, n_ctx=4096, seed=123, verbose=False)
            try:
                if not llm.metadata.get("tokenizer.chat_template"):
                    raise ValueError("Missing chat template")
                load_wall = time.perf_counter()-t
                def generate(title, content, tokens):
                    return llm.create_chat_completion(messages=[{"role":"user","content":
                        PROMPT.format(title=title, content=content)}], temperature=0.0,
                        max_tokens=tokens)
                generate("Warm-up", "This is a warm-up review.", 4)
                with checkpoint.open("a", encoding="utf-8") as f:
                    for row in df.iloc[previous:].itertuples(index=False):
                        t, c = time.perf_counter(), time.process_time()
                        response = generate(row.title, row.content, 16)
                        wall, cpu = time.perf_counter()-t, time.process_time()-c
                        raw = response["choices"][0]["message"]["content"] or ""
                        pred = parse(raw)
                        record = dict(sample_rank=int(row.sample_rank), review_id=row.review_id,
                                      label=int(row.label), prediction=pred, valid=pred!=-1,
                                      raw_output=raw, wall_seconds=wall, cpu_seconds=cpu,
                                      n_output_tokens=response.get("usage",{}).get("completion_tokens"))
                        f.write(json.dumps(record)+"\n")
                        f.flush()
                        os.fsync(f.fileno())
                        records.append(record)
                        if len(records)%10==0:
                            print(f"{a.quant}: {len(records)}/{len(df)}", flush=True)
            finally:
                llm.close()
        peak = mem.peak/2**20
    pred = pd.DataFrame(records)
    pred.to_csv(out,index=False)
    scored = [p if p in (0,1) else 1-y for y,p in zip(pred.label,pred.prediction)]
    metrics = dict(config, accuracy=accuracy_score(pred.label,scored),
                   invalid_count=int((pred.prediction==-1).sum()),
                   invalid_rate=float((pred.prediction==-1).mean()),
                   inference_wall_seconds=float(pred.wall_seconds.sum()),
                   inference_cpu_seconds=float(pred.cpu_seconds.sum()),
                   last_session_load_wall_seconds=load_wall,
                   last_session_peak_rss_mib=peak, resumed_from=previous)
    for avg in ("binary","macro"):
        pr,rc,f1,_ = precision_recall_fscore_support(pred.label,scored,average=avg,zero_division=0)
        metrics.update({f"precision_{avg}":float(pr),f"recall_{avg}":float(rc),f"f1_{avg}":float(f1)})
    wall = metrics["inference_wall_seconds"]
    metrics.update(reviews_per_second=len(df)/wall,estimated_400k_hours=400000*wall/len(df)/3600)
    if a.device=="gpu":
        metrics["gpu_info"]=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader"],text=True).strip()
    out.with_suffix(".json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))

if __name__ == "__main__":
    main()
