# Phi-3 quantization benchmark

Run from the repository root. Use the existing seed-123 ranked samples, not regenerated samples. The final benchmark uses the first 2,000 balanced test reviews; few-shot examples are the first two training pilot reviews.

## Environment

Install pandas, psutil, scikit-learn, huggingface_hub and matplotlib. CPU build: `CMAKE_ARGS="-DGGML_NATIVE=OFF" pip install --no-cache-dir --no-binary=llama-cpp-python llama-cpp-python==0.3.38`. For Colab Tesla T4 CUDA build: `CMAKE_ARGS="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75" pip install --no-cache-dir llama-cpp-python==0.3.38`. Verify GPU offload with `python -c "import llama_cpp; print(llama_cpp.llama_supports_gpu_offload())"`.

Download Phi-3-mini-4k-instruct-Q4_K_M.gguf and Phi-3-mini-4k-instruct-Q8_0.gguf from bartowski/Phi-3-mini-4k-instruct-GGUF into models/. Do not commit weights.

## Commands

```sh
python src/quantization.py --q4 models/Phi-3-mini-4k-instruct-Q4_K_M.gguf --q8 models/Phi-3-mini-4k-instruct-Q8_0.gguf --sizes 2000 --threads 4 --split test --mode zero --device cpu
python src/quantization.py --q4 models/Phi-3-mini-4k-instruct-Q4_K_M.gguf --q8 models/Phi-3-mini-4k-instruct-Q8_0.gguf --sizes 2000 --threads 4 --split test --mode zero --device gpu
python src/quantization.py --q4 models/Phi-3-mini-4k-instruct-Q4_K_M.gguf --q8 models/Phi-3-mini-4k-instruct-Q8_0.gguf --sizes 2000 --threads 4 --split test --mode few --device gpu
python src/eman_plot_results.py
```

Use --sizes 20 --split pilot for a zero-shot smoke test. CPU is the default; GPU outputs are separated under results/eman/gpu. The new device interface has not yet been runtime-tested; historical GPU results used the same inference code with n_gpu_layers=-1 set locally.

For separate GPU memory profiling, run `nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv -lms 100 > gpu_monitor.csv` in another terminal during a 50-review GPU run, then stop monitoring. This measures device-wide memory, not process RSS.

Invalid predictions (-1) count as incorrect; macro F1 averages the two target labels. Timing excludes model loading; CPU seconds sum across threads. RSS is sampled host process memory. Full-dataset runtime is extrapolated, not measured. See benchmark_summary.csv for completed runs.
