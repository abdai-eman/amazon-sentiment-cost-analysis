# Phi-3 Mini quantization: final aligned results (7 December 2026)

**Scope.** This report documents only Eman's Phi-3 Mini experiments: quantization, inference performance, prompting, resource use and error analysis. Group-wide model comparisons are outside this individual branch.

## Research question and setup

Does 4-bit Phi-3 Mini maintain sentiment classification quality comparable to 8-bit while reducing model footprint and compute costs? Both Phi-3 Mini 4k-instruct GGUF configurations (Q4_K_M and Q8_0) were evaluated in zero-shot mode on the **same first 2,000 ranked Amazon reviews**, balanced 1,000 positive and 1,000 negative. The locked test manifest was created with seed 123; ordered review IDs SHA-256: `116f2f537e39c9288575b8def25c16263d52a4ed87a5f8aa82463e667422bf16`. No test examples were used as few-shot demonstrations.

The aligned prompt follows the shared evaluation instruction from [reference commit 416cdea](https://github.com/abdai-eman/amazon-sentiment-cost-analysis/blob/416cdeaeed5d6ac0e84bbf9e502a7424469e4415/src/deepseek.py):

```text
Classify the sentiment of the following Amazon product review as positive or negative.

Title: {title}
Review: {content}

Answer with exactly one word: positive or negative.
```

Sampling is greedy (`temperature=0`), context 4096, seed 123, 16 maximum output tokens; the first occurrence of “positive” or “negative” after any closing `</think>` is parsed, otherwise output is invalid. For consistency with the shared evaluation protocol, an invalid label counts as incorrect via replacement with the opposite ground-truth class before computing binary and macro F1. The source code is [`src/phi3_aligned.py`](../src/phi3_aligned.py). The embedded Phi-3 chat template is used.

**Hardware/software:** Kaggle Python 3.13.16, CUDA 13.0, `llama-cpp-python==0.3.37`, Tesla T4 15 GiB per device. The Q4 and Q8 jobs ran **simultaneously** on different T4 devices, each with `CUDA_VISIBLE_DEVICES` restricted to one GPU and `threads=4`. Concurrent execution can affect resource contention; this is a measured, not perfectly isolated, comparison. Loading and a warm-up call are excluded from summed per-review inference time. Peak host RSS comes from process sampling, **not device VRAM**.

## Verified full-test results

| Measure | Phi-3 Q4_K_M | Phi-3 Q8_0 |
|---|---:|---:|
| Test reviews | 2,000 | 2,000 |
| Accuracy | **95.20%** | 95.10% |
| Binary precision / recall | 97.98% / 92.30% | 98.18% / 91.90% |
| Binary F1 | **95.06%** | 94.94% |
| Macro F1 | **95.196%** | 95.095% |
| Invalid predictions | 9 (0.45%) | 8 (0.40%) |
| Inference time (2,000) | **221.09 s** | 227.54 s |
| Throughput | **9.05 reviews/s** | 8.79 reviews/s |
| GGUF model size | **2.393 GB** | 4.061 GB |
| Observed peak process RSS | **2,726.93 MiB** | 4,319.33 MiB |
| Linear estimate for 400,000 | **12.28 h** | 12.64 h |

Source metrics: [Q4](../results/eman/aligned_gpu_q4.json) · [Q8](../results/eman/aligned_gpu_q8.json) · [joint summary](../results/eman/benchmark_summary_aligned.csv). Q4 is 41.07% smaller on disk and consumed 36.87% less observed host process RSS. In this simultaneous run, its summed inference time was 2.83% shorter. The small runtime difference may reflect scheduling and concurrent system load as well as model quantization.

## Paired error analysis

All 2,000 predictions were rechecked against their ground-truth labels. The confusion matrices below retain invalid as a separate output column (negative = 0, positive = 1).

| Model / true class | Pred. invalid | Pred. negative | Pred. positive |
|---|---:|---:|---:|
| Q4 / negative (1,000) | 2 | 981 | 17 |
| Q4 / positive (1,000) | 7 | 70 | 923 |
| Q8 / negative (1,000) | 1 | 983 | 16 |
| Q8 / positive (1,000) | 7 | 74 | 919 |

The observed valid-label errors are concentrated on **positive reviews incorrectly classified as negative** (70 Q4; 74 Q8), compared with 17 Q4 and 16 Q8 false positives. This is a property of these test outputs, not proof of intrinsic sentiment bias. Q4's nine invalid responses are six `mixed` and three `neutral`; Q8's eight invalid responses are five `mixed` and three `neutral`. Off-label responses demonstrate imperfect compliance with the strict binary instruction.

The paired correctness table is: **1,897 both correct**, **7 Q4-only correct**, **5 Q8-only correct**, and **91 both wrong**. Thus 12 reviews have different correctness outcomes; exact McNemar test **p = 0.7744**. Paired bootstrap (10,000 resamples, seed 123) gives an approximate 95% confidence interval for the Q4-minus-Q8 accuracy difference of **-0.25 to +0.45 percentage points**. The observed 0.10-point advantage does **not** establish statistical superiority. Review IDs such as `test_109185` and `test_173126` appear among shared mistakes, but assigning a semantic cause would require independently inspecting the review contents.

[Classification accuracy and F1](../figures/eman/aligned_quality.svg) · [Inference elapsed time](../figures/eman/aligned_runtime.svg) · [Host-memory comparison](../figures/eman/aligned_memory.svg) · [Errors](../figures/eman/aligned_errors.svg).

## Cost, scaling and limitations

A simple linear throughput extrapolation to **400,000** reviews predicts 12.28 h (Q4) or 12.64 h (Q8) on the measured T4 setup; this is **not a measured 400k run** and omits repeated loads, queueing, variance in length, cloud overhead, data transfer and any GPU availability interruptions. At an **illustrative, not observed** charge of $0.50 per GPU-hour, the inference-only estimated charges would be approximately **$6.14** (Q4) and **$6.32** (Q8). Kaggle/Colab usage is not assigned an actual dollar cost. Device-wide instantaneous VRAM snapshots during the runs were about 4,219 MiB (Q4) and 5,761 MiB (Q8); these are **not verified run peaks** and do not replace process RSS.

A prior historical, non-aligned experiment using a different prompt and `max_tokens=8` produced CPU Q4 accuracy 94.45% and a 10,523.86 s inference runtime on Codespaces; older GPU zero/few-shot results are in [legacy summary](../results/eman/benchmark_summary.csv). **Do not pool those with this aligned experiment.** Full CPU Q8 was interrupted and has no final measurements. A CPU-vs-GPU speedup computed from those different systems and prompts would be confounded. 

## Historical Phi-3 experiments (separate protocol)

These completed 2,000-review runs used the earlier eight-token prompt and legacy scoring. They are reported separately from the aligned 16-token results above.

| Configuration | Accuracy | Legacy macro F1 | Invalid | Inference seconds |
|---|---:|---:|---:|---:|
| CPU Q4 zero-shot | 94.45% | 95.01% | 24 | 10,523.86 |
| GPU Q4 zero-shot | 94.05% | 94.92% | 37 | 285.09 |
| GPU Q8 zero-shot | 94.30% | 95.32% | 43 | 459.73 |
| GPU Q4 few-shot | 92.05% | 94.31% | 96 | 209.57 |
| GPU Q8 few-shot | 91.05% | 93.82% | 119 | 231.51 |

In the historical GPU experiments, few-shot prompting reduced accuracy and increased invalid outputs for both quantizations, despite lower measured inference times. The historical CPU Q4 and GPU Q4 zero-shot runs show a 36.91x observed system-level speedup, not an isolated accelerator effect. CPU Q8 did not finish. [Historical accuracy](../figures/eman/legacy_quality.svg) · [Historical runtime](../figures/eman/legacy_runtime.svg) · [Historical invalid outputs](../figures/eman/legacy_invalid.svg).

## Reproducibility and provenance

- Both complete 2,000-review CSVs, model output text, row timings, process logs, JSONL checkpoints and config files are preserved in the user-exported **`eman_final_aligned_results.zip`**. Their original CSV SHA-256 hashes appear in [the compact archive](../results/eman/aligned_predictions_compact.json).
- This Git branch publishes **every categorical prediction**, packed without losing any of the 4,000 labels, via [`aligned_predictions_compact.json`](../results/eman/aligned_predictions_compact.json); the test sample IDs/ground truth are already versioned in `data/samples/shared_test_ranked.csv`. The [analysis script](../src/eman_aligned_analysis.py) reconstructs the complete rank/ID/true/prediction table, evaluates both models and emits the full error set. It cannot reconstruct raw generated text or per-row timings, which are retained in the original ZIP.
- Exact aligned inference source: [`src/phi3_aligned.py`](../src/phi3_aligned.py), independently runtime-tested using `llama-cpp-python 0.3.37`. Its checkpointing writes every review and supports `--resume`.
- **Conclusion:** Among the tested configurations, Phi-3 Q4 offers the stronger observed storage/memory efficiency with statistically indistinguishable accuracy relative to Q8. This does not imply the same ranking on other hardware, review distributions or financial billing plans.

## Independent raw-result verification (10 December 2026)

The original exported CSVs were checked locally against the ranked shared sample: all 4,000 predictions, ranks, IDs, labels, raw-output parsing, binary/macro metrics, invalid counts and summed timing agree with the reported results. The paired counts and bootstrap interval above were independently reproduced. Process CPU time during GPU inference was **222.221817422 s (Q4)** and **228.714115509 s (Q8)**; these are host process CPU times, not GPU computation time. The raw CSV SHA-256 values match the compact archive metadata. Full CPU Q8 remains incomplete. The complete raw exports are available in the separately prepared Eman_Final_Verified_Results.zip; they are not yet committed to this repository. A fresh GitHub checkout could not be obtained in the verification environment, so full clean-checkout reproduction remains pending. No new model inference was performed.
