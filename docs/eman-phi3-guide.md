# Phi-3: aligned final benchmark (December 7, 2026)

This is the **completed GPU zero-shot** protocol. The older commands in `src/quantization.py` remain available for historical runs, but use the new script for the shared-protocol Phi-3 evaluation.

## Data & prompt

Shared seed-123 ranked manifest; first 2,000 balanced test reviews; SHA256 of joined ordered IDs: `116f2f537e39c9288575b8def25c16263d52a4ed87a5f8aa82463e667422bf16`. `src/phi3_aligned.py` uses the shared evaluation prompt from [commit 416cdea](https://github.com/abdai-eman/amazon-sentiment-cost-analysis/commit/416cdeaeed5d6ac0e84bbf9e502a7424469e4415), uses model-specific GGUF chat template, temperature=0, 16 tokens, seed=123, context=4096, and the same first-answer-label parsing convention and invalid-as-incorrect scoring. Requires pandas, psutil, sklearn, scipy for analysis, and llama-cpp-python with CUDA GPU offload.

**Actually tested configuration:** Kaggle Python 3.13.16, CUDA 13.0, Tesla T4 x2, `llama-cpp-python==0.3.37` from the compatible prebuilt CUDA wheel. Verify `python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"` reports True. Model files from `bartowski/Phi-3-mini-4k-instruct-GGUF` (`Q4_K_M` and `Q8_0`); do not commit GGUF weights.

## Reproduce the inference

```bash
CUDA_VISIBLE_DEVICES=0 python src/phi3_aligned.py --model models/Phi-3-mini-4k-instruct-Q4_K_M.gguf --quant Q4_K_M --device gpu --limit 2000 --split test --output results/eman/aligned_gpu_q4.csv
CUDA_VISIBLE_DEVICES=1 python src/phi3_aligned.py --model models/Phi-3-mini-4k-instruct-Q8_0.gguf --quant Q8_0 --device gpu --limit 2000 --split test --output results/eman/aligned_gpu_q8.csv
```

Use distinct outputs, and for interrupted runs use `--resume` with exactly the same arguments. Refuses an existing non-resume output. These were run **concurrently**, one model per T4. The 20-review Q4 smoke test passed before full runs.

## Reconstruct published prediction data

```bash
python src/eman_aligned_analysis.py
```

The script restores all 4,000 output labels from `results/eman/aligned_predictions_compact.json` in the locked sample order and saves `results/eman/aligned_reconstructed_predictions.csv` and `aligned_disagreements_and_errors.csv`. It also independently recalculates accuracy and F1 and performs an exact paired McNemar test. The complete raw output and per-row timing CSVs are in `eman_final_aligned_results.zip`, retained outside Git because they were uploaded via chat. **Never conflate** those aligned runs with `benchmark_summary.csv` (legacy eight-token different-prompt runs).

For findings, plots, inference assumptions and limitations, see [final report](eman-phi3-report.md). No changes have been made to teammates' work or `main`.
