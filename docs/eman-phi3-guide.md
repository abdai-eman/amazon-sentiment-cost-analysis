# Eman — Phi-3 CPU experiments

Use the existing seed-123 samples. Do not regenerate them.

## Setup (Windows PowerShell)
From the repository root, with your virtual environment activated:
    python -m pip install -r requirements.txt
    python -m pip install llama-cpp-python

Use two GGUF files converted from the same Phi-3-mini-4k-instruct checkpoint: Q4_K_M and Q8_0. Place them in models/. Record their source and exact filenames. Model weights are not committed.

## Pilot (training data only)
    python src/quantization.py --q4 models/phi3-q4.gguf --q8 models/phi3-q8.gguf --sizes 20 --threads 4

Replace filenames with actual downloaded filenames. Agree on thread count, prompt and final sample size with the team before test evaluation.

## Final comparison
Example, if the pilot supports 1000 reviews:
    python src/quantization.py --q4 models/phi3-q4.gguf --q8 models/phi3-q8.gguf --sizes 100 500 1000 --threads 4 --split test

## Few-shot comparison
    python src/quantization.py --q4 models/phi3-q4.gguf --q8 models/phi3-q8.gguf --sizes 100 --threads 4 --split test --mode few

Few-shot examples come from the training pilot. Compare the same 100 test reviews with zero-shot. Do not select prompts based on test scores.

Results appear in results/eman/. CSV files contain predictions and per-review timing. JSON files contain aggregate metrics. Invalid responses use prediction -1 and count as wrong. RSS is sampled process memory, not system-wide memory. CPU seconds sum CPU usage across threads, while wall seconds measure elapsed time. Model loading is measured separately. The 400k estimate is extrapolated from measured throughput.

The scripts are not yet tested with real model weights. If installation, chat template or model loading fails, resolve that before collecting final results. Record hardware and software versions and coordinate a common machine with the team.
