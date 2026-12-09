"""Run one Phi-3 CPU/GPU benchmark from the repository root."""
import argparse
from llm_inference import run

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--quant", choices=["Q4_K_M", "Q8_0"], required=True)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--split", choices=["pilot", "test"], default="pilot")
    p.add_argument("--mode", choices=["zero", "few"], default="zero")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", required=True)
    p.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    a = p.parse_args()
    if a.threads < 1:
        p.error("Threads must be positive")
    run(a.model, a.quant, a.limit, a.split, a.mode, a.threads, a.output, device=a.device)

if __name__ == "__main__":
    main()
