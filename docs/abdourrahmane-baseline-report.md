# Baseline, metrics, computational cost and model comparison (Abdourrahmane)

## Baseline: TF-IDF and logistic regression

As a traditional reference model, we trained a logistic regression classifier on TF-IDF features. From the 3,593,735 cleaned training reviews, a random sample of 300,000 was drawn (seed 123) to keep tuning feasible on a CPU. Each review's title and content were concatenated. The vectorizer lower-cases the text and uses unigrams and bigrams, so that negations such as "not good" are kept as one feature. It ignores terms occurring in fewer than five reviews, keeps the 200,000 most frequent features and applies sublinear term-frequency scaling. The regularization parameter C was tuned on a stratified 20% validation split taken from the training sample, never from the test data, to avoid leakage. Of the values tested (0.25 to 8), C = 4 gave the best validation F1 (0.928, accuracy 0.928). Higher values started to overfit: at C = 8, F1 dropped to 0.927. The final model was then retrained on the full 300,000-review sample in 47.6 s of wall-clock time (47.3 s CPU time) on a laptop CPU, including vocabulary construction.

## Evaluation metrics

All models were evaluated with the same shared script (evaluation.py) on the same 2,000 reviews: the first 2,000 of the shared, label-balanced test sample, in rank order. We report accuracy, precision, recall and F1, with the positive class (label 1) as the reference. Following the common protocol, invalid outputs (LLM answers that contained neither "positive" nor "negative") are counted as incorrect: they are replaced by the opposite of the true label before scoring. To check that all results are comparable, the script was run on the existing DeepSeek predictions and reproduced the reported values exactly (accuracy 0.6175, F1 0.4244). The logistic regression always outputs a valid class, so its invalid rate is 0. In addition, the baseline was evaluated on the full cleaned test set (399,914 reviews), where it reached an accuracy of 0.931 and an F1 of 0.931. This confirms that the 2,000-review sample (accuracy 0.927) gives a representative estimate.

## Computational cost

Cost was measured in the same way for every model: wall-clock time and process CPU time (`time.perf_counter` and `time.process_time`), peak RAM of the process (host memory, in MiB, i.e. 2^20 bytes), and throughput in reviews per second. Model loading and inference were timed separately, and all inference times exclude model loading. The estimated time for the full test set is computed as 400,000 divided by the measured throughput.

| Model | Hardware | Inference wall time (2,000 reviews) | Process CPU time | Reviews/s | Peak host RAM (MiB) | Est. time for 400,000 reviews |
|---|---|---|---|---|---|---|
| Logistic regression | CPU (AMD laptop) | 0.15 s | 0.14 s | 13,707 | 291 | 29 s (measured: 25.6 s) |
| DeepSeek R1 1.5B (no think) | CPU (Intel, 8 threads) | 5,188 s | 38,761 s | 0.39 | 6,154 | 288 h (about 12 days) |
| DeepSeek R1 1.5B (think) | RTX 3060 Ti GPU | 26,839 s | 26,348 s | 0.07 | 5,079 | 1,491 h (about 62 days) |
| Phi-3 Mini 4-bit | Tesla T4 GPU | 221 s | 222 s | 9.05 | 2,727 | 12.3 h |
| Phi-3 Mini 8-bit | Tesla T4 GPU | 228 s | 229 s | 8.79 | 4,319 | 12.6 h |

The logistic regression classified the 2,000 shared reviews in 0.15 s and needed 291 MiB of RAM. It is about 1,500 times faster than Phi-3 Mini 4-bit, even though Phi-3 ran on a GPU and the baseline on a laptop CPU, and about 35,000 times faster than DeepSeek R1 1.5B on CPU. For the baseline, the time for the full test set did not have to be estimated: it classified all 399,914 cleaned test reviews in 25.6 s (25.5 s CPU time), close to the 29 s predicted from the 2,000-review run. The peak RAM of that full run (2,043 MiB) is mostly caused by holding the 400,000 review texts in memory, not by the model itself, so the 2,000-review value is used for the comparison. Training cost is reported separately: the final baseline model was trained in 47.6 s, while the language models were used without any training (zero-shot prompting).

CPU time must be read differently depending on the hardware. On a CPU-only run, CPU time measures the real computing work: DeepSeek's CPU time without reasoning (38,761 s) is about 7.5 times its wall-clock time (5,188 s) because the computation was spread over 8 threads. On a GPU run, the heavy computation happens on the graphics card, which process CPU time does not measure. For the GPU runs (Phi-3 Mini and DeepSeek with reasoning), CPU time is almost equal to wall-clock time, because the CPU mostly prepares the inputs and waits for the GPU. A CPU time of 222 s for Phi-3 Mini 4-bit therefore does not mean that it needed less computation than DeepSeek on CPU: it needed a GPU in addition. For the same reason, the RAM column only shows host memory. GPU runs also used memory on the graphics card (for example 3,461 MiB of VRAM for DeepSeek with reasoning), which is not included in the table.

## Model comparison and answer to the research question

| Model | Accuracy | F1 | Reviews/s | Peak host RAM (MiB) |
|---|---|---|---|---|
| Phi-3 Mini 4-bit | 0.952 | 0.951 | 9.05 | 2,727 |
| Phi-3 Mini 8-bit | 0.951 | 0.949 | 8.79 | 4,319 |
| Logistic regression | 0.927 | 0.927 | 13,707 | 291 |
| DeepSeek R1 1.5B (think) | 0.852 | 0.836 | 0.07 | 5,079 |
| DeepSeek R1 1.5B (no think) | 0.618 | 0.424 | 0.39 | 6,154 |

Figures: `figures/comparison_quality_vs_speed.png`, `figures/comparison_peak_ram.png` and `figures/comparison_time_400k.png`. Speeds differ by a factor of about 100,000, so the speed and time axes use a logarithmic scale.

**Phi-3 Mini** is the only model that is more accurate than the baseline. Its gain is 2.5 percentage points of accuracy, which means about 50 fewer errors on the 2,000 shared reviews. This gain is paid for with an inference about 1,500 times slower, about 9 times more host RAM and the need for a GPU: 12 hours instead of 26 seconds for the full test set.

**DeepSeek R1 1.5B** is both slower and less accurate than the baseline. Without reasoning, it labels most reviews as negative: it finds only 28% of the positive reviews (718 of 1,000 positives classified as negative), which explains its low F1 of 0.42. With reasoning, its accuracy rises to 0.852, but each review then needs about 300 generated tokens, which makes it the most expensive model in the study.

**Quantization** improves the trade-off at no visible cost in quality. Phi-3 Mini in 4-bit and 8-bit reached practically the same accuracy (0.952 vs 0.951), while the 4-bit version was slightly faster and needed 37% less host memory (2,727 vs 4,319 MiB) and a 41% smaller model file (2.4 vs 4.1 GB). Quantization therefore makes a language model cheaper to run, but not nearly cheap enough to close the gap with the baseline.

**Answer to the research question.** For binary sentiment classification of Amazon reviews, the small language models tested do not improve quality enough to justify their computational cost. A TF-IDF and logistic regression baseline reaches 92.7% accuracy at a tiny fraction of the cost and runs on an ordinary laptop CPU. A quantized Phi-3 Mini is only worth considering when a gain of about 2.5 points matters more than speed and hardware, and when the volume of reviews is small. The optional larger models (Mistral 7B, Llama 3 8B) were not run: DeepSeek R1 1.5B already needed an estimated 12 days on CPU for the full test set, so models about five times larger did not fit the time budget.

## Limitations

- **Hardware.** The common protocol planned one CPU machine for all models, but the runs used different hardware (AMD laptop CPU, Intel CPU, RTX 3060 Ti and Tesla T4 GPUs). The exact speed ratios are therefore approximate. The differences are so large (factors of 1,500 to 35,000) that they would not change the conclusion.
- **Batch vs one review at a time.** The baseline classifies all reviews in one batch, while the language models generate an answer review by review. This is the normal way to use each model, but it is part of the speed difference.
- **GPU vs CPU cost.** Process CPU time and host RAM do not capture the work and memory of a GPU, so the GPU runs look cheaper in these two columns than they really are.
- **Sample size.** The language models were evaluated on 2,000 reviews because of their cost. At this size, an accuracy value is precise to about ±1 percentage point (95% confidence interval). The 0.1-point difference between the two Phi-3 versions is therefore not meaningful, while the 2.5-point gap between Phi-3 and the baseline is larger than this margin. The baseline's result on the full test set (0.931 vs 0.927) supports that the sample is representative.
- **Baseline training data.** The baseline was trained on a 300,000-review sample, not on all 3.6 million training reviews. More data could raise its accuracy slightly, which would only strengthen the conclusion.
- **Seed.** The shared sample was created with seed 123 instead of the seed 42 written in the work plan. This does not affect the results, but the report should state the seed actually used.

## How to reproduce (baseline and comparison)

All commands are run from the project root on Windows (PowerShell). The cleaned data and the trained model are not stored in the repository; the commands below recreate them.

**1. Environment** (Python 3.12 was used; 3.10 also works):

```
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Raw data.** Downloads Amazon Polarity from Hugging Face into `data/raw/` (3,600,000 train and 400,000 test reviews, original order kept):

```
python src/download_raw.py
```

**3. Cleaning and shared sample.** Writes `data/processed/` and `data/samples/` (about 5–10 minutes):

```
python src/data_preparation.py
```

Check that `shared_test_ids_sha256` in `logs/data_preparation_stats.json` is `cc05d923b822b7461f0e051786e7ba98827ff6de3eb4bbc112868b7103bc81f9`. If it matches, the shared test sample is identical to the one used by all models.

**4. Train the baseline.** Tunes C on a validation split, trains the final model and saves it to `models/baseline_logreg.joblib`; training information goes to `results/baseline_training.json` (about 2 minutes):

```
python src/baseline.py
```

**5. Benchmark the baseline.** Each command is run separately so that peak RAM is measured per run. Results are added to `results/baseline_summary.csv`, with per-review predictions in `results/baseline_<tag>_predictions.csv`:

```
python src/benchmark.py --input data/samples/shared_test_ranked.parquet --n 2000 --tag n2000
python src/benchmark.py --input data/processed/test --tag full
```

**6. Score any predictions file** with the shared evaluation (invalid outputs count as incorrect):

```
python src/evaluation.py results/deepseek_final_nothink_cpu_n2000_predictions.csv
```

**7. Combined comparison.** Reads the baseline, DeepSeek and Phi-3 results and writes `results/comparison_table.csv` and the three `figures/comparison_*.png` graphs:

```
python src/compare_models.py
```

**8. Mock deployment.** Classifies a single review with the trained baseline:

```
python src/predict.py "Broke after two days, total waste of money."
python src/predict.py --title "Love it" "Works perfectly and arrived early."
```
