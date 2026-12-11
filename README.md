# Cost–Performance Analysis of Small Language Models versus Logistic Regression for Amazon Review Sentiment Classification

**Big Data Project | Group 11 | December 2026**

A comparative study of sentiment classification quality, inference runtime, CPU time, peak memory usage, and computational efficiency across Logistic Regression, Phi-3 Mini, and DeepSeek R1 1.5B using the Amazon Polarity dataset.


![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Dask](https://img.shields.io/badge/Dask-FDA061?logo=dask&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E)
![CUDA](https://img.shields.io/badge/CUDA-76B900?logo=nvidia&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)

---

## Project at a Glance

| Dataset | Shared benchmark | Model configurations | Best observed accuracy |
| :---: | :---: | :---: | :---: |
| 4 million reviews | 2,000 reviews | 5 | 95.20% |

| Fastest classifier | Best observed accuracy | Recommended deployment |
| :---: | :---: | :---: |
| Logistic Regression | Phi-3 Mini Q4 | Logistic Regression |

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Team Contributions](#2-team-contributions)
3. [System Architecture](#3-system-architecture)
4. [Repository Structure](#4-repository-structure)
5. [Installation](#5-installation)
6. [Data Engineering Pipeline](#6-data-engineering-pipeline)
7. [Big Data Scalability](#7-big-data-scalability)
8. [Logistic Regression Training](#8-logistic-regression-training)
9. [DeepSeek Implementation](#9-deepseek-implementation)
10. [Phi-3 Mini and Quantization](#10-phi-3-mini-and-quantization)
11. [Evaluation Methodology](#11-evaluation-methodology)
12. [Cost–Performance Analysis](#12-costperformance-analysis)
13. [Error Analysis](#13-error-analysis)
14. [Deployment Strategy](#14-deployment-strategy)
15. [Reproducibility](#15-reproducibility)
16. [Automated Verification](#16-automated-verification)
17. [Limitations](#17-limitations)
18. [Conclusion](#18-conclusion)
19. [References](#19-references)

---

## 1. Project Overview

Small Language Models (SLMs) provide advanced natural language understanding capabilities but introduce additional computational requirements compared with traditional machine-learning approaches.

This project investigates whether their improvements in sentiment classification justify their computational cost in a large-scale Amazon review classification scenario.

### Research Question

> Do small language models provide sufficient improvements in sentiment classification quality to justify their additional computational cost compared with traditional machine learning?

### Project Objectives

- Build a reproducible data engineering pipeline for approximately four million reviews.
- Evaluate Pandas and Dask scalability.
- Train and optimize a TF-IDF Logistic Regression classifier.
- Implement pretrained Phi-3 Mini and DeepSeek R1 inference.
- Investigate 4-bit and 8-bit quantization.
- Compare zero-shot and few-shot prompting.
- Measure classification quality, runtime, CPU time and memory consumption.
- Develop a practical mock deployment strategy.

### Evaluated Models

| Model | Approach | Configuration |
|---|---|---|
| Logistic Regression | Supervised machine learning | TF-IDF |
| Phi-3 Mini | Pretrained SLM | 4-bit Q4_K_M |
| Phi-3 Mini | Pretrained SLM | 8-bit Q8_0 |
| DeepSeek R1 Distill Qwen 1.5B | Pretrained SLM | Without reasoning |
| DeepSeek R1 Distill Qwen 1.5B | Pretrained SLM | With reasoning |

Logistic Regression is trained on the project dataset. The language models use pretrained weights and prompting rather than task-specific fine-tuning.

---

## 2. Team Contributions

| Member | Technical responsibilities |
|---|---|
| Antony | Data acquisition, preprocessing, Dask scalability, DeepSeek inference and evaluation |
| Abdourrahmane | TF-IDF, Logistic Regression training, hyperparameter optimization, shared evaluation, global cost analysis . |
| Eman | Phi-3 Mini, reusable inference implementation, quantization, CPU/GPU benchmarking, prompting, error analysis and reproducibility and mock deployment|

---

## 3. System Architecture

The project follows a modular architecture separating data engineering, model implementation, evaluation and deployment.

```mermaid
flowchart TD
    A["Amazon Polarity Dataset<br/>4 million reviews"] --> B["Data Acquisition"]
    B --> C["Cleaning, Deduplication<br/>and Leakage Prevention"]
    C --> D["Pandas / Dask Processing"]
    D --> E["Cleaned Parquet Datasets"]

    E --> F["Training Sample<br/>300,000 reviews"]
    E --> G["Shared Benchmark<br/>2,000 reviews"]

    F --> H["TF-IDF + Logistic Regression"]
    G --> H
    G --> I["Phi-3 Mini<br/>4-bit / 8-bit"]
    G --> J["DeepSeek R1 1.5B<br/>Think / No-think"]

    H --> K["Shared Evaluation"]
    I --> K
    J --> K

    K --> L["Classification Quality"]
    K --> M["Computational Cost"]

    L --> N["Model Selection"]
    M --> N

    N --> O["Mock Deployment"]

    classDef data fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef model fill:#fef3c7,stroke:#d97706,color:#78350f
    classDef evaluation fill:#ccfbf1,stroke:#0d9488,color:#134e4a

    class A,B,C,D,E,F,G data
    class H,I,J model
    class K,L,M,N,O evaluation
```

### Technology Stack

| Layer | Technologies |
|---|---|
| Data acquisition | Hugging Face Datasets |
| Data engineering | Pandas, Dask, PyArrow |
| Storage | Apache Parquet, CSV, JSON |
| Machine learning | Scikit-learn |
| Language models | Transformers, PyTorch, llama-cpp-python |
| GPU acceleration | NVIDIA CUDA |
| Resource monitoring | Psutil |
| Visualization | Matplotlib, Seaborn |
| Reproducibility | Git, GitHub Actions |
| Mock deployment | Python CLI, Joblib |

---

## 4. Repository Structure

```text
amazon-sentiment-cost-analysis/
│
├── .github/
│   └── workflows/
│       └── eman-reproducibility.yml
│
├── data/
│   └── samples/
│       ├── pilot_train.csv
│       ├── shared_test_ids.csv
│       ├── shared_test_ranked.csv
│       └── shared_test_ranked.parquet
│
├── src/
│   ├── download_raw.py
│   ├── inspect_raw.py
│   ├── data_preparation.py
│   ├── scalability.py
│   │
│   ├── baseline.py
│   ├── benchmark.py
│   ├── evaluation.py
│   │
│   ├── deepseek.py
│   ├── analyze_deepseek.py
│   │
│   ├── llm_inference.py
│   ├── phi3.py
│   ├── phi3_aligned.py
│   ├── quantization.py
│   ├── eman_aligned_analysis.py
│   ├── eman_aligned_plots.py
│   ├── eman_plot_results.py
│   │
│   ├── compare_models.py
│   └── predict.py
│
├── docs/
├── figures/
├── logs/
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

Large raw datasets and model weights are excluded from Git version control. The repository provides acquisition scripts, external model references, evaluation samples, experimental results and reproduction instructions.

---

## 5. Installation

### 5.1 Clone the repository

```bash
git clone https://github.com/abdai-eman/amazon-sentiment-cost-analysis.git
cd amazon-sentiment-cost-analysis
```

### 5.2 Create a virtual environment

```bash
python -m venv .venv
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

### 5.3 Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install scipy joblib
```

Install PyTorch according to the available CPU or GPU environment:

https://pytorch.org/get-started/locally/

Additional Phi-3 inference dependencies are documented in Section 10.

### 5.4 Experimental Environments

| Experiment | Computing environment |
|---|---|
| Logistic Regression | AMD CPU |
| DeepSeek without reasoning | Intel CPU, 8 threads |
| DeepSeek with reasoning | NVIDIA RTX 3060 Ti |
| Phi-3 CPU | GitHub Codespaces, 4 logical cores |
| Historical Phi-3 GPU | Google Colab, Tesla T4 |
| Final Phi-3 GPU | Kaggle, two Tesla T4 GPUs |

Different hardware and Python environments were used during experimentation. Hardware-specific dependencies must be configured accordingly.

A GPU is recommended for reproducing the language-model experiments within a practical time budget.

---

## 6. Data Engineering Pipeline

### 6.1 Dataset

The project uses the publicly available Amazon Polarity dataset.

**Dataset source:** [Hugging Face — Amazon Polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity)

| Dataset | Original records | Cleaned records |
|---|---:|---:|
| Training | 3,600,000 | 3,593,735 |
| Testing | 400,000 | 399,914 |
| **Total** | **4,000,000** | **3,993,649** |

Each review contains a title, textual content and binary sentiment label.

| Label | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Positive |

### 6.2 Download the Dataset

```bash
python src/download_raw.py
```

Raw data is stored in:

```text
data/raw/
```

### 6.3 Preprocessing

```bash
python src/data_preparation.py
```

The preprocessing pipeline includes text normalization, whitespace cleaning, stable review identifiers, duplicate removal, conflicting-label handling, leakage prevention and stratified sampling.

The cleaned datasets are stored in Apache Parquet format.

```text
data/processed/
```

### 6.4 Data Processing and Sampling Map

```mermaid
flowchart TD
    A["4,000,000 Raw Reviews"] --> B["Data Preprocessing"]

    B --> C["3,593,735 Cleaned<br/>Training Reviews"]
    B --> D["399,914 Cleaned<br/>Testing Reviews"]

    C --> E["300,000 Reviews<br/>Baseline Training"]
    C --> F["200 Reviews<br/>Training Pilot"]

    D --> G["5,000 Ranked<br/>Test Reviews"]
    G --> H["2,000 Shared<br/>Benchmark Reviews"]

    H --> I["1,000 Negative"]
    H --> J["1,000 Positive"]

    classDef blue fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef teal fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class A,B,C,D blue
    class E,F,G,H,I,J teal
```

### 6.5 Reproducible Sampling

The ranked test sample uses random seed `123`.

The first 2,000 ranked reviews form the common final evaluation benchmark for all five model configurations.

The benchmark contains 1,000 positive and 1,000 negative reviews.

**Shared manifest SHA-256**

```text
cc05d923b822b7461f0e051786e7ba98827ff6de3eb4bbc112868b7103bc81f9
```

**Ordered 2,000-review identifier SHA-256**

```text
116f2f537e39c9288575b8def25c16263d52a4ed87a5f8aa82463e667422bf16
```

These identifiers support consistent evaluation and verification of sample identity across implementations.

### Data Artifacts

| Artifact | Description |
|---|---|
| [Data preparation statistics](logs/data_preparation_stats.json) | Cleaning and preprocessing measurements |
| [Shared test identifiers](data/samples/shared_test_ids.csv) | Review identifiers |
| [Ranked test sample](data/samples/shared_test_ranked.csv) | Shared evaluation dataset |
| [Parquet test sample](data/samples/shared_test_ranked.parquet) | Efficient benchmark storage |
| [Pilot training sample](data/samples/pilot_train.csv) | Small-scale experimentation |

---

## 7. Big Data Scalability

The scalability experiment evaluates Pandas and Dask across increasing dataset sizes.

### Experimental Design

```mermaid
flowchart LR
    A["Increasing Dataset Sizes"] --> B["Pandas"]
    A --> C["Dask Threads"]
    A --> D["Dask Processes"]

    B --> E["Runtime"]
    C --> E
    D --> E

    B --> F["Peak Memory"]
    C --> F
    D --> F

    E --> G["Scalability Analysis"]
    F --> G
```

| Parameter | Configuration |
|---|---|
| Dataset sizes | 250K, 500K, 1M, 2M, 3.6M |
| Processing configurations | 3 |
| Repetitions per configuration | 3 |
| Total benchmark runs | 45 |

### Reproduce the Full Benchmark

```bash
python src/scalability.py
```

### Small-Scale Demonstration

```bash
python src/scalability.py --sizes 100000 200000 --repeats 1
```

### Scalability Results

Results for 3.6 million reviews:

| Processing engine | Median runtime | Median peak RAM |
|---|---:|---:|
| Pandas | 83.47 s | 9,308.9 MiB |
| Dask threads | 81.67 s | **3,454.0 MiB** |
| Dask processes | **37.94 s** | 9,389.0 MiB |

### Runtime Comparison

![Scalability runtime](figures/scalability_time.png)

### Memory Comparison

![Scalability memory](figures/scalability_ram.png)

### Key Findings

- Dask multiprocessing achieves approximately 2.2× faster processing than Pandas.
- Dask threading reduces observed peak memory consumption by approximately 63%.
- Processing configuration should be selected according to runtime and available memory constraints.

### Experimental Artifacts

- [Raw measurements](results/scalability_raw.csv)
- [Scalability summary](results/scalability_summary.csv)
- [Experimental environment](results/scalability_environment.json)

---

## 8. Logistic Regression Training

Logistic Regression provides the traditional machine-learning baseline.

### 8.1 Training Architecture

```mermaid
flowchart TD
    A["300,000 Training Reviews"] --> B["Combine Title and Content"]
    B --> C["Stratified 80/20 Split"]
    C --> D["TF-IDF Vectorization"]
    D --> E["Hyperparameter Search"]
    E --> F["Best C = 4"]
    F --> G["Retrain on 300,000 Reviews"]
    G --> H["Serialized Joblib Pipeline"]
    H --> I["Shared Benchmark Evaluation"]
    H --> J["Full Test Evaluation"]
    H --> K["Mock Deployment"]

    classDef blue fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef teal fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class A,B,C,D,E,F,G blue
    class H,I,J,K teal
```

### 8.2 Training Configuration

| Parameter | Value |
|---|---|
| Training sample | 300,000 reviews |
| Random seed | 123 |
| Feature extraction | TF-IDF |
| N-grams | Unigrams and bigrams |
| Maximum features | 200,000 |
| Minimum document frequency | 5 |
| Sublinear TF scaling | Enabled |
| Validation split | 20%, stratified |
| Solver | liblinear |
| Maximum iterations | 1,000 |

### 8.3 Hyperparameter Optimization

The regularization parameter is evaluated over:

```text
C = 0.25, 0.5, 1, 2, 4, 8
```

The best configuration is `C = 4`, achieving approximately 92.8% validation F1.

The final classifier is retrained using the complete 300,000-review training sample.

### 8.4 Reproduce Training

```bash
python src/baseline.py
```

The trained model is serialized to:

```text
models/baseline_logreg.joblib
```

### 8.5 Evaluate the Model

**Shared benchmark**

```bash
python src/benchmark.py --input data/samples/shared_test_ranked.parquet --n 2000 --tag n2000
```

**Full cleaned test dataset**

```bash
python src/benchmark.py --input data/processed/test --tag full
```

### 8.6 Training and Evaluation Results

| Metric | Result |
|---|---:|
| Final training wall time | 47.64 s |
| Final training CPU time | 47.31 s |
| Shared benchmark accuracy | 92.70% |
| Shared benchmark F1 | 92.70% |
| Full test accuracy | 93.09% |
| Full test inference time | 25.565 s |

The baseline memory measurement uses a Windows-specific process-memory attribute and may require adaptation on other operating systems.

### Technical Artifacts

- [Baseline implementation](src/baseline.py)
- [Training measurements](results/baseline_training.json)
- [Benchmark summary](results/baseline_summary.csv)
- [Shared benchmark predictions](results/baseline_n2000_predictions.csv)
- [Baseline technical report](docs/abdourrahmane-baseline-report.md)

---

## 9. DeepSeek Implementation

**Model:** [DeepSeek R1 Distill Qwen 1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)

DeepSeek is evaluated using two inference strategies: reasoning and non-reasoning.

### 9.1 Inference Architecture

```mermaid
flowchart TD
    A["Shared Test Review"] --> B["Sentiment Prompt"]
    B --> C{"Inference Mode"}
    C --> D["No-think<br/>16 Output Tokens"]
    C --> E["Think<br/>1,024 Output Tokens"]
    D --> F["Response Parser"]
    E --> F
    F --> G{"Valid Sentiment?"}
    G -->|Yes| H["Positive / Negative"]
    G -->|No| I["Invalid Prediction"]
    H --> J["Evaluation and Resource Logs"]
    I --> J
```

### 9.2 Configuration

| Parameter | Without reasoning | With reasoning |
|---|---|---|
| Device | CPU | GPU |
| Precision | FP32 | FP16 |
| Maximum output tokens | 16 | 1,024 |
| Decoding | Greedy | Greedy |
| Evaluation sample | 2,000 | 2,000 |

The implementation includes model-specific chat formatting, response parsing, invalid-response detection, incremental prediction storage, checkpoint resumption and resource monitoring.

### 9.3 Reproduce Inference

**Quick demonstration**

```bash
python src/deepseek.py --input data/samples/shared_test_ranked.parquet --n 20 --mode nothink --device cpu --tag demo
```

**CPU benchmark without reasoning**

```bash
python src/deepseek.py --input data/samples/shared_test_ranked.parquet --n 2000 --mode nothink --device cpu --threads 8 --tag reproduction
```

**GPU benchmark with reasoning**

```bash
python src/deepseek.py --input data/samples/shared_test_ranked.parquet --n 2000 --mode think --device cuda --tag reproduction
```

### 9.4 Experimental Results

| Metric | Without reasoning | With reasoning |
|---|---:|---:|
| Accuracy | 61.75% | 85.15% |
| Binary F1 | 42.44% | 83.56% |
| Invalid prediction rate | 2.60% | 2.20% |
| Inference wall time | 5,188.35 s | 26,839.33 s |
| Peak host RAM | 6,154.4 MiB | 5,078.7 MiB |

### Confusion Matrix

![DeepSeek confusion matrix](figures/deepseek_confusion.png)

The reasoning configuration achieves higher classification quality but requires substantially more generation time. Hardware and precision differences prevent attributing the entire runtime difference to reasoning alone.

### Technical Artifacts

- [DeepSeek implementation](src/deepseek.py)
- [Benchmark summary](results/deepseek_summary.csv)
- [Error analysis](results/deepseek_error_analysis.txt)
- [CPU predictions](results/deepseek_final_nothink_cpu_n2000_predictions.csv)
- [GPU predictions](results/deepseek_final_think_cuda_n2000_predictions.csv)

---

## 10. Phi-3 Mini and Quantization

**Original model:** [Microsoft Phi-3 Mini 4K Instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)

**Quantized weights:** [Phi-3 Mini GGUF](https://huggingface.co/bartowski/Phi-3-mini-4k-instruct-GGUF)

### 10.1 Quantization Architecture

```mermaid
flowchart TD
    A["Pretrained Phi-3 Mini"] --> B["4-bit GGUF<br/>Q4_K_M"]
    A --> C["8-bit GGUF<br/>Q8_0"]

    D["Identical Shared Reviews"] --> E["Shared Sentiment Prompt"]

    B --> F["4-bit Inference"]
    C --> G["8-bit Inference"]

    E --> F
    E --> G

    F --> H["Prediction and Resource Logs"]
    G --> H

    H --> I["Accuracy and F1"]
    H --> J["Runtime and Memory"]
    H --> K["Model Storage"]

    I --> L["Quantization Trade-off"]
    J --> L
    K --> L

    classDef blue fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef teal fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class A,B,C,D,E,F,G blue
    class H,I,J,K,L teal
```

The project evaluates existing quantized GGUF weights rather than quantizing the original model from scratch.

### 10.2 Model Storage

| Configuration | Model storage |
|---|---:|
| Q4_K_M — 4-bit | 2.393 GB |
| Q8_0 — 8-bit | 4.061 GB |

### 10.3 Download Model Weights

```bash
hf download bartowski/Phi-3-mini-4k-instruct-GGUF Phi-3-mini-4k-instruct-Q4_K_M.gguf --local-dir models

hf download bartowski/Phi-3-mini-4k-instruct-GGUF Phi-3-mini-4k-instruct-Q8_0.gguf --local-dir models
```

### 10.4 Install Inference Dependencies

**CPU configuration**

```bash
pip install llama-cpp-python==0.3.38
```

**Final GPU experimental configuration**

The final aligned experiments used Kaggle, CUDA 13.0 and `llama-cpp-python==0.3.37`.

```bash
pip install llama-cpp-python==0.3.37 --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu130
```

Verify GPU offloading support:

```bash
python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"
```

Expected result for a compatible GPU installation:

```text
True
```

### 10.5 Final Benchmark Configuration

| Parameter | Value |
|---|---|
| Evaluation reviews | 2,000 |
| Random seed | 123 |
| Context length | 4,096 |
| Maximum output tokens | 16 |
| Temperature | 0 |
| CPU threads per process | 4 |
| Prompting | Zero-shot |
| GPU | NVIDIA Tesla T4 |

### 10.6 Reproduce Inference

**Small CPU demonstration**

```bash
python src/phi3_aligned.py --model models/Phi-3-mini-4k-instruct-Q4_K_M.gguf --quant Q4_K_M --device cpu --limit 20 --split test --output results/eman/aligned_demo.csv
```

**Final 4-bit GPU benchmark**

```bash
CUDA_VISIBLE_DEVICES=0 python src/phi3_aligned.py --model models/Phi-3-mini-4k-instruct-Q4_K_M.gguf --quant Q4_K_M --device gpu --limit 2000 --split test --output results/eman/aligned_reproduction_q4.csv
```

**Final 8-bit GPU benchmark**

```bash
CUDA_VISIBLE_DEVICES=1 python src/phi3_aligned.py --model models/Phi-3-mini-4k-instruct-Q8_0.gguf --quant Q8_0 --device gpu --limit 2000 --split test --output results/eman/aligned_reproduction_q8.csv
```

The final experiments ran concurrently on two Tesla T4 GPUs.

For a single-GPU system, execute the experiments sequentially using GPU index `0`.

Interrupted runs can be resumed using the `--resume` argument with identical experiment settings.

### 10.7 Final Quantization Results

| Metric | 4-bit | 8-bit |
|---|---:|---:|
| Accuracy | **95.20%** | 95.10% |
| Binary F1 | **95.06%** | 94.94% |
| Macro F1 | 95.20% | 95.09% |
| Invalid predictions | 9 | 8 |
| Inference wall time | **221.09 s** | 227.54 s |
| Process CPU time | 222.22 s | 228.71 s |
| Peak host RAM | **2,726.9 MiB** | 4,319.3 MiB |
| Reviews per second | **9.05** | 8.79 |

### Classification Quality

![Phi-3 classification quality](figures/eman/aligned_quality.svg)

### Inference Runtime

![Phi-3 runtime](figures/eman/aligned_runtime.svg)

### Memory Consumption

![Phi-3 memory](figures/eman/aligned_memory.svg)

### Quantization Benefits

| Resource | Reduction using 4-bit |
|---|---:|
| Model storage | 41.07% |
| Observed peak host RAM | 36.87% |
| Observed inference runtime | 2.83% |

The 4-bit configuration preserves comparable classification quality while reducing storage and memory requirements.

The observed 0.10 percentage-point accuracy difference does not establish statistical superiority of either quantization configuration.

### 10.8 Historical Zero-Shot and Few-Shot Experiments

Earlier experiments investigated prompting and hardware configurations.

| Configuration | Accuracy | Inference time |
|---|---:|---:|
| CPU Q4 zero-shot | 94.45% | 10,523.86 s |
| GPU Q4 zero-shot | 94.05% | 285.09 s |
| GPU Q8 zero-shot | 94.30% | 459.73 s |
| GPU Q4 few-shot | 92.05% | 209.57 s |
| GPU Q8 few-shot | 91.05% | 231.51 s |

![Historical classification quality](figures/eman/legacy_quality.svg)

![Historical inference runtime](figures/eman/legacy_runtime.svg)

![Historical invalid responses](figures/eman/legacy_invalid.svg)

Few-shot prompting did not improve classification accuracy in these experiments.

Historical results are kept separate from the final comparison because they use different prompts, generation limits and scoring protocols.

### Technical Artifacts

- [Reusable inference implementation](src/llm_inference.py)
- [Final aligned inference implementation](src/phi3_aligned.py)
- [Phi-3 implementation guide](docs/eman-phi3-guide.md)
- [Phi-3 experimental report](docs/eman-phi3-report.md)
- [Final benchmark summary](results/eman/benchmark_summary_aligned.csv)
- [Final predictions](results/eman/aligned_predictions_by_rank.csv)
- [Historical benchmark summary](results/eman/benchmark_summary.csv)

---

## 11. Evaluation Methodology

### 11.1 Shared Evaluation Protocol

All final configurations are evaluated on the same balanced sample of 2,000 Amazon reviews.

```mermaid
flowchart LR
    A["Shared Test Sample<br/>Seed 123"] --> B["Logistic Regression"]
    A --> C["Phi-3 Q4"]
    A --> D["Phi-3 Q8"]
    A --> E["DeepSeek No-think"]
    A --> F["DeepSeek Think"]

    B --> G["Common Scoring"]
    C --> G
    D --> G
    E --> G
    F --> G

    G --> H["Quality Metrics"]
    G --> I["Resource Metrics"]
    H --> J["Final Comparison"]
    I --> J
```

### 11.2 Shared Language-Model Prompt

```text
Classify the sentiment of the following Amazon product review as positive or negative.

Title: {title}
Review: {content}

Answer with exactly one word: positive or negative.
```

Phi-3 and DeepSeek retain their respective model-specific chat templates.

### 11.3 Classification Metrics

| Metric | Definition |
|---|---|
| Accuracy | Correct predictions divided by total predictions |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1-score | 2 × Precision × Recall / (Precision + Recall) |
| Invalid rate | Invalid predictions divided by total predictions |

Binary precision, recall and F1 use positive sentiment as the reference class.

Invalid outputs are counted as incorrect by assigning them the opposite of their true label for metric computation.

### 11.4 Computational Metrics

| Metric | Purpose |
|---|---|
| Model loading time | Initialization overhead |
| Inference wall time | Elapsed prediction time |
| Process CPU time | CPU resource consumption |
| Peak host RAM | Process memory requirements |
| Throughput | Reviews processed per second |
| Model storage | Weight-file size |
| Estimated processing time | Large-scale feasibility |

GPU VRAM and host RAM are distinct resources. Process CPU time does not measure GPU computational work.

Model loading is measured separately from inference.

---

## 12. Cost–Performance Analysis

### 12.1 Classification Quality Dashboard

| Model | Accuracy | Binary F1 | Invalid rate |
|---|---:|---:|---:|
| Logistic Regression | 92.70% | 92.70% | 0.00% |
| Phi-3 Mini Q4 | **95.20%** | **95.06%** | 0.45% |
| Phi-3 Mini Q8 | 95.10% | 94.94% | 0.40% |
| DeepSeek No-think | 61.75% | 42.44% | 2.60% |
| DeepSeek Think | 85.15% | 83.56% | 2.20% |

```mermaid
xychart-beta
    title "Classification Accuracy (%)"
    x-axis ["LogReg", "Phi-3 Q4", "Phi-3 Q8", "DS No-think", "DS Think"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [92.7, 95.2, 95.1, 61.75, 85.15]
```

### 12.2 Computational Cost Dashboard

| Model | Wall time | CPU time | Peak host RAM | Reviews/s |
|---|---:|---:|---:|---:|
| Logistic Regression | **0.146 s** | **0.141 s** | **290.5 MiB** | **13,707.2** |
| Phi-3 Q4 | 221.09 s | 222.22 s | 2,726.9 MiB | 9.05 |
| Phi-3 Q8 | 227.54 s | 228.71 s | 4,319.3 MiB | 8.79 |
| DeepSeek No-think | 5,188.35 s | 38,761.40 s | 6,154.4 MiB | 0.3855 |
| DeepSeek Think | 26,839.33 s | 26,347.58 s | 5,078.7 MiB | 0.0745 |

### Quality versus Processing Speed

![Quality versus speed](figures/comparison_quality_vs_speed.png)

### Peak Host Memory

![Peak memory comparison](figures/comparison_peak_ram.png)

### 12.3 Large-Scale Processing Estimates

Estimated processing time is calculated using measured throughput:

```text
Throughput = Number of reviews / Inference wall time

Estimated hours = 400,000 / Throughput / 3,600
```

| Model | Estimated time for 400,000 reviews |
|---|---:|
| Logistic Regression | **29 seconds** |
| Phi-3 Mini Q4 | 12.28 hours |
| Phi-3 Mini Q8 | 12.64 hours |
| DeepSeek No-think | 288.23 hours |
| DeepSeek Think | 1,491.42 hours |

![Estimated processing time](figures/comparison_time_400k.png)

The Logistic Regression classifier additionally processed the full cleaned test dataset of 399,914 reviews in 25.565 seconds.

The language-model processing times for 400,000 reviews are extrapolated estimates, not measured full-dataset runs.

### 12.4 Practical Cost–Performance Trade-off

| Decision criterion | Preferred configuration |
|---|---|
| Highest observed accuracy | Phi-3 Mini Q4 |
| Highest throughput | Logistic Regression |
| Lowest observed host memory | Logistic Regression |
| Smaller Phi-3 model storage | Phi-3 Mini Q4 |
| High-volume classification | Logistic Regression |
| Accuracy-prioritized SLM inference | Phi-3 Mini Q4 |

Phi-3 Q4 improves observed accuracy by 2.50 percentage points compared with Logistic Regression, while requiring substantially more inference time and memory.

The runtime comparisons describe the measured systems rather than a controlled same-hardware comparison.

### 12.5 Regenerate Comparison Figures

```bash
python src/compare_models.py
```

[Download the complete comparison table](results/comparison_table.csv)

---

## 13. Error Analysis

Error analysis investigates incorrect classifications and invalid model outputs.

### 13.1 Phi-3 Classification Errors

| Configuration | Correct | Incorrect, including invalid | Invalid |
|---|---:|---:|---:|
| Phi-3 Q4 | 1,904 | 96 | 9 |
| Phi-3 Q8 | 1,902 | 98 | 8 |

![Phi-3 error analysis](figures/eman/aligned_errors.svg)

### 13.2 Paired Quantization Comparison

| Prediction outcome | Number of reviews |
|---|---:|
| Both models correct | 1,897 |
| Only Q4 correct | 7 |
| Only Q8 correct | 5 |
| Both models incorrect | 91 |
| Total | 2,000 |

The paired results indicate that both quantization configurations produce highly similar classification outcomes.

### 13.3 DeepSeek Error Patterns

The non-reasoning configuration demonstrates low positive-class recall.

The reasoning configuration improves classification quality but introduces additional generation overhead and can produce neutral, mixed or truncated responses.

### 13.4 Classification Challenges

Potential sources of classification difficulty include:

- Negation.
- Sarcasm.
- Mixed positive and negative opinions.
- Ambiguous sentiment.
- Failure to follow output-format instructions.

These categories provide a framework for interpreting sentiment classification errors.

### Error Analysis Artifacts

- [DeepSeek error analysis](results/deepseek_error_analysis.txt)
- [Phi-3 confusion counts](results/eman/aligned_confusion_counts.csv)
- [Phi-3 experimental report](docs/eman-phi3-report.md)

---

## 14. Deployment Strategy

### 14.1 Model Selection

Logistic Regression is selected for mock deployment because of its competitive accuracy, high throughput, low memory consumption and CPU compatibility.

### 14.2 Deployment Architecture

```mermaid
flowchart LR
    A["User / Application"] --> B["Review Title and Content"]
    B --> C["Python CLI<br/>predict.py"]
    C --> D["Saved Joblib Pipeline"]
    D --> E["TF-IDF Vectorizer"]
    E --> F["Logistic Regression"]
    F --> G["Sentiment"]
    F --> H["Confidence"]
    F --> I["Inference Latency"]

    classDef blue fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef teal fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class A,B,C,D,E,F blue
    class G,H,I teal
```

### 14.3 Prepare the Deployment Model

```bash
python src/baseline.py
```

This generates the serialized classifier:

```text
models/baseline_logreg.joblib
```

### 14.4 Execute the Mock Deployment

**Positive review**

```bash
python src/predict.py --title "Love it" "Works perfectly and arrived early."
```

**Negative review**

```bash
python src/predict.py "Broke after two days, total waste of money."
```

The command-line interface returns:

- Predicted sentiment.
- Model confidence.
- Inference latency.

### 14.5 Deployment Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant CLI as Python CLI
    participant P as Saved ML Pipeline

    U->>CLI: Submit review
    CLI->>P: Load model
    CLI->>P: Request prediction
    P->>P: TF-IDF transformation
    P->>P: Sentiment classification
    P-->>CLI: Prediction and probability
    CLI-->>U: Sentiment, confidence, latency
```

### 14.6 Production Deployment Roadmap

The implemented CLI demonstrates how a trained model can be integrated into a practical application.

A future production system could expose the classifier through a REST API or incorporate it into a distributed batch-processing pipeline.

```mermaid
flowchart LR
    A["Implemented CLI"] -.-> B["Future REST API"]
    B -.-> C["Containerized Service"]
    C -.-> D["Distributed Processing"]
    D -.-> E["Monitoring and Retraining"]
```

Production considerations include input validation, privacy, monitoring, model versioning and periodic performance evaluation.

The REST API and containerized service are proposed extensions, not implemented production services.

---

## 15. Reproducibility

The repository supports three levels of reproduction according to available hardware and time.

```mermaid
flowchart TD
    A["Clone Repository"] --> B["Install Dependencies"]
    B --> C{"Reproduction Objective"}

    C --> D["Option A<br/>Published Analysis"]
    C --> E["Option B<br/>Data and Baseline"]
    C --> F["Option C<br/>Complete Experiments"]

    D --> G["Reconstruct Predictions"]
    G --> H["Verify Metrics and Figures"]

    E --> I["Download and Clean Data"]
    I --> J["Train Logistic Regression"]
    J --> K["Test Mock Deployment"]

    F --> L["Run Scalability"]
    L --> M["Train Baseline"]
    M --> N["Run DeepSeek and Phi-3"]
    N --> O["Regenerate Comparisons"]

    H --> P["Reproducibility Evidence"]
    K --> P
    O --> P

    classDef teal fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class P teal
```

### Option A — Reproduce Published Analysis

This option avoids downloading large model weights and rerunning expensive language-model inference.

```bash
pip install -r requirements.txt
pip install scipy joblib

python src/eman_aligned_analysis.py
python src/eman_aligned_plots.py
python src/compare_models.py
```

These scripts reconstruct published categorical predictions, verify selected metrics and regenerate comparison figures.

### Option B — Reproduce Data Pipeline and Baseline

```bash
python src/download_raw.py
python src/data_preparation.py
python src/baseline.py
python src/benchmark.py --input data/samples/shared_test_ranked.parquet --n 2000 --tag n2000
python src/predict.py "Excellent product, highly recommended."
```

This option reproduces data acquisition, preprocessing, supervised training, evaluation and mock deployment.

### Option C — Reproduce Complete Experiments

1. Download the Amazon Polarity dataset.
2. Execute data preprocessing.
3. Run the Pandas and Dask scalability experiments.
4. Train and evaluate Logistic Regression.
5. Configure DeepSeek and Phi-3 dependencies.
6. Download pretrained model weights.
7. Execute the inference commands in Sections 9 and 10.
8. Regenerate comparison figures.
9. Execute the mock deployment.

Full language-model reproduction may require several hours depending on available hardware.

### Reproducibility Controls

| Control | Implementation |
|---|---|
| Random sampling | Seed 123 |
| Evaluation consistency | Shared ranked benchmark |
| Sample verification | SHA-256 identifiers |
| Model configuration | Documented parameters |
| Interrupted inference | Checkpoint resumption |
| Experimental evidence | CSV and JSON artifacts |
| Visualization | Reusable plotting scripts |
| Automated verification | GitHub Actions |

---

## 16. Automated Verification

The repository includes an automated GitHub Actions workflow for the Phi-3 analysis pipeline.

**Workflow:** [.github/workflows/eman-reproducibility.yml](.github/workflows/eman-reproducibility.yml)

```mermaid
flowchart LR
    A["GitHub Actions"] --> B["Checkout Repository"]
    B --> C["Install Dependencies"]
    C --> D["Reconstruct Predictions"]
    D --> E["Verify Selected Metrics"]
    E --> F["Generate Figures"]
    F --> G["Workflow Success"]

    classDef success fill:#dcfce7,stroke:#16a34a,color:#14532d
    class G success
```

### Verification Evidence

[View successful GitHub Actions run](https://github.com/abdai-eman/amazon-sentiment-cost-analysis/actions/runs/48499703989)

The workflow verifies reconstruction of published categorical predictions, consistency of selected evaluation metrics and figure generation.

It does not repeat full language-model inference or verify the entire integrated project.

Complete original Phi-3 raw generation and per-review timing exports are retained separately and are not currently published in GitHub.

---

## 17. Limitations

| Limitation | Implication |
|---|---|
| Different experimental hardware | Runtime comparisons are not strictly hardware-controlled |
| Batch versus individual inference | Different execution strategies affect throughput |
| CPU time measurements | GPU computational work is not captured |
| Host RAM versus VRAM | Memory measurements represent different resources |
| Shared 2,000-review benchmark | Language-model quality is evaluated on a subset |
| Full-dataset extrapolation | Estimated SLM runtimes are not measured full runs |
| Baseline training sample | Training uses 300,000 rather than all available reviews |
| Interrupted CPU Q8 run | Excluded from completed benchmark results |
| Historical prompting protocol | Earlier Phi-3 experiments are reported separately |
| Sampling seed deviation | Actual seed 123 replaces originally proposed seed |
| Dependency portability | Some hardware-specific setup is required |
| Monetary and energy costs | Actual electricity consumption and cloud expenditure were not measured |

Larger models such as Mistral 7B and Llama 3 8B were excluded because of computational and time constraints.

---

## 18. Conclusion

This project implements an end-to-end Big Data sentiment classification system integrating scalable data processing, supervised machine learning, pretrained language-model inference, quantization, resource monitoring and mock deployment.

### Principal Findings

| Finding | Experimental evidence |
|---|---|
| Dask improves processing scalability | Approximately 2.2× speedup using multiprocessing |
| Phi-3 achieves the highest observed accuracy | 95.20% using 4-bit quantization |
| Quantization reduces resource requirements | 41.07% lower model storage using Q4 |
| Logistic Regression provides the highest throughput | Approximately 13,707 reviews per second |
| Few-shot prompting is not always beneficial | Lower accuracy in historical Phi-3 experiments |
| Reasoning introduces computational overhead | DeepSeek reasoning requires substantially longer generation time |

The results demonstrate that higher classification accuracy does not necessarily translate into a better deployment choice.

For high-volume binary sentiment classification, Logistic Regression provides the most practical computational trade-off among the evaluated configurations.

Phi-3 Mini Q4 offers an alternative when classification quality is prioritized over processing speed.

### Final Model Selection

```mermaid
flowchart TD
    A["Sentiment Classification Requirement"] --> B{"Primary Priority"}

    B -->|Throughput and efficiency| C["Logistic Regression"]
    B -->|Classification accuracy| D["Phi-3 Mini Q4"]

    C --> E["High-volume CPU Processing"]
    D --> F["Accuracy-prioritized SLM Inference"]

    classDef blue fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef teal fill:#ccfbf1,stroke:#0d9488,color:#134e4a
    class C,E blue
    class D,F teal
```

---

## 19. References

### Dataset

- [Amazon Polarity Dataset](https://huggingface.co/datasets/fancyzhx/amazon_polarity)

### Pretrained Models

- [Microsoft Phi-3 Mini 4K Instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct)
- [Phi-3 Mini GGUF Quantized Models](https://huggingface.co/bartowski/Phi-3-mini-4k-instruct-GGUF)
- [DeepSeek R1 Distill Qwen 1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)

### Technical Frameworks

- [Dask Documentation](https://docs.dask.org/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [PyTorch Documentation](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- [Apache Parquet](https://parquet.apache.org/)
- [GitHub Actions](https://docs.github.com/en/actions)

---

### Group 11 — Big Data Project

**Data Engineering · Machine Learning · Small Language Models · Computational Efficiency · Reproducibility**

December 2026
