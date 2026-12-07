# Phi-3 Mini: cost–performance analysis

## Method
Phi-3-mini-4k-instruct GGUF Q4_K_M and Q8_0 were evaluated on the same balanced 2,000-review ranked test prefix (seed 123; sample ID SHA256 116f2f537e39c9288575b8def25c16263d52a4ed87a5f8aa82463e667422bf16). Inference used llama-cpp-python 0.3.38, context 4096, temperature zero, maximum eight generated tokens and the embedded chat template. The parser accepts a leading positive or negative token; other outputs are invalid. Few-shot uses two training examples. CPU: four-core Codespace; GPU: Colab Tesla T4. Historical GPU runs used a local GPU-offload setting.

## Results
See [benchmark summary](../results/eman/benchmark_summary.csv). GPU Q8 zero-shot achieved the highest GPU accuracy (94.30%) and macro F1 (95.32%). GPU Q4 zero-shot was 38.0% faster in elapsed inference time than Q8 zero-shot (285.09 versus 459.73 seconds), with only 0.25 percentage points lower accuracy. Q4 model size was 2,393,231,360 bytes versus 4,061,221,376 bytes for Q8 (41.1% reduction). Separate 50-review monitoring runs recorded peak device memory of 4211 and 5755 MiB respectively (26.8% reduction). Host RSS is not VRAM.

CPU Q4 achieved 94.45% accuracy and 95.01% macro F1 in 10,523.86 seconds. GPU Q4 zero-shot was 36.9 times faster in these environments. Hardware differs, so this is an observed system-level comparison rather than a controlled accelerator-only effect.

## Error analysis
| Run | False positive | False negative | Invalid | Total |
|---|---:|---:|---:|---:|
| GPU Q4 zero |25|57|37|119|
| GPU Q8 zero |20|51|43|114|
| GPU Q4 few |17|46|96|159|
| GPU Q8 few |12|48|119|179|
| CPU Q4 zero |25|62|24|111|

Invalid predictions are separate from binary false positives/negatives. Across runs there are 682 error instances, not necessarily unique reviews. Few-shot increased invalid outputs and reduced accuracy in both quantizations. Selected examples suggest mixed sentiment (test_109860), packaging criticism despite product satisfaction (test_173126), and possible label ambiguity (test_109185). These are qualitative interpretations, not exhaustive category counts. False negatives exceed false positives among valid errors; this alone does not establish a general model bias.

## Cost and scalability
Extrapolating measured throughput to 400,000 reviews yields CPU Q4 zero 584.66 hours, GPU Q4 zero 15.84 hours, GPU Q8 zero 25.54 hours, GPU Q4 few 11.64 hours and GPU Q8 few 12.86 hours. At an illustrative GPU rate of USD 0.50/hour, the respective GPU costs are USD 7.92, 12.77, 5.82 and 6.43. These are scenarios, not actual charges; loading, idle time and billing overhead are excluded.

## Conclusion and limitations
GPU Q4 zero-shot is a strong efficiency compromise among completed runs. Q8 zero-shot offers slightly better GPU classification metrics. Few-shot is faster in these measurements but less accurate and produces more invalid responses. CPU Q8 is still running; no result is imputed. The new device CLI requires a smoke test. Raw prediction archives and final figures remain to be published. Comparison with logistic regression and DeepSeek belongs in the shared group analysis.

## Cross-model prompt alignment — pending verification
The original Phi-3 system instruction was: `Classify the sentiment of the Amazon product review. Reply with exactly one word: positive or negative.` The review title and content were joined by a newline. Few-shot used the first two ranked training examples. DeepSeek prompt equivalence has not been established: Antony's committed src/deepseek.py was empty at inspection. Do not describe the cross-model comparison as prompt-controlled until the actual DeepSeek prompt, examples and parsing rules are confirmed. Preserve historical results; any harmonized reruns must be recorded separately.
