# Memory-Efficient Attention Kernel for Long-Context LLMs

A fused **OpenAI Triton** tiled causal forward-attention kernel implementing **online softmax** and **Grouped-Query Attention (GQA)** to eliminate the $O(N^2)$ High-Bandwidth Memory (HBM) bottleneck in long-context Large Language Models (LLMs).

Evaluated on an **NVIDIA RTX 4500 Ada Generation (24 GB GDDR6)** workstation, the kernel reduces auxiliary attention memory complexity from quadratic $O(N^2)$ to linear $O(N)$—achieving **99.0% VRAM reduction** and a **204.6x speedup** at 16,384 tokens, scaling smoothly to **65,536 tokens**, and enabling live **12,048-token** Needle-in-a-Haystack retrieval inside `Qwen/Qwen2.5-1.5B-Instruct`.

---

## Key Features

- **IO-Aware SRAM Tiling:** Slices Query ($Q$), Key ($K$), and Value ($V$) tensors into $64 \times 64$ blocks inside on-chip SRAM, avoiding materialization of the $N \times N$ attention score matrix in slow VRAM.
- **Single-Pass Online Softmax:** Tracks running row maxima ($m_i$) and normalization denominators ($l_i$) across key-value tiles with dynamic rescaling ($\alpha = e^{m_i - m_{\text{new}}}$) for exact FP16 numerical equivalence.
- **Native Grouped-Query Attention (GQA):** Maps multiple query heads to shared key-value heads directly in pointer arithmetic (`off_kv_hz = off_hz // n_rep`) without duplicating $K/V$ tensors in memory.
- **Drop-In Hugging Face Integration:** Registers cleanly into `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS` for zero-modification inference on modern LLMs.

---

### 1. Summary of All Experiments Conducted

| Experiment Phase | Script | Target Workload & Configuration | Key Metric | Experimental Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **1. Numerical Accuracy Verification** | `run_experiment.py` | $B=1, H=32, D=64, N=1,024$, `FP16`, Causal Masking | Max Absolute Error vs. PyTorch | **`0.001953`** (`Match: True`) |
| **2. Short-to-Medium Context Scaling** | `run_experiment.py` | $N \in \{1,024,\ 2,048,\ 4,096,\ 8,192\}$ tokens | VRAM Reduction & Speedup | **78.1% – 97.9% VRAM saved**; **22.3x – 28.6x faster** |
| **3. VRAM Cliff Crossover Benchmark** | `run_experiment.py` | $N = 16,384$ tokens ($B=1, H=32, D=64$, `FP16`) | Peak VRAM & Latency | **99.0% VRAM saved** (`336.12 MB` vs. `33,360.12 MB`); **204.6x speedup** |
| **4. Ultra-Long Context Stress Test** | `run_experiment.py` | $N \in \{32,768,\ 65,536\}$ tokens ($B=1, H=32, D=64$) | OOM Resilience & Linear Scaling | Completed 65,536 tokens in **`1,296.12 MB`** (`217.831 ms`); PyTorch hit **`OOM`** |
| **5. End-to-End LLM Inference (Cold & Warm)** | `demo_llm.py` | `Qwen/Qwen2.5-1.5B-Instruct` (1.54B params, 28 layers, GQA: 12 Q / 2 KV heads, $D=128$, `FP16`) on **12,048 tokens** | Needle-in-a-Haystack Retrieval (`TITAN-4500-ADA`) | **100% exact retrieval**; **`4,052.38 MB`** peak VRAM; **`1.98s`** warm / **`2.88s`** cold |

---

### 2. Detailed Sequence-Length Scaling Table (`run_experiment.py`)

| Sequence Length ($N$) | Standard PyTorch VRAM | Custom Triton VRAM | VRAM Reduction | Standard PyTorch Latency | Custom Triton Latency | Speedup | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1,024** | 165.12 MB | **36.12 MB** | 78.1% | 1.493 ms | **0.067 ms** | **22.3x** | Both Pass |
| **2,048** | 561.12 MB | **56.12 MB** | 90.0% | 6.082 ms | **0.231 ms** | **26.3x** | Both Pass |
| **4,096** | 2,129.12 MB | **96.12 MB** | 95.5% | 24.415 ms | **0.879 ms** | **27.8x** | Both Pass |
| **8,192** | 8,369.12 MB | **176.12 MB** | 97.9% | 97.812 ms | **3.418 ms** | **28.6x** | Both Pass |
| **16,384** | 33,360.12 MB *(RAM spill)* | **336.12 MB** | **99.0%** | 2,777.755 ms | **13.574 ms** | **204.6x** | PyTorch Spills to System RAM |
| **32,768** | `OOM` *(Crash)* | **656.12 MB** | — | `OOM` | **54.171 ms** | — | **Only Custom Triton Succeeds** |
| **65,536** | `OOM` *(Crash)* | **1,296.12 MB** | — | `OOM` | **217.831 ms** | — | **Only Custom Triton Succeeds** |

---

### 3. Live End-to-End LLM Inference Telemetry (`demo_llm.py`)

| Parameter / Metric | Value | Notes |
| :--- | :--- | :--- |
| **LLM Model** | `Qwen/Qwen2.5-1.5B-Instruct` | 1.54B parameters (~3.08 GB FP16 weights), 28 layers |
| **Attention Mechanism** | Grouped-Query Attention (GQA) | 12 Query heads, 2 Key-Value heads (6:1 ratio), $D = 128$ |
| **Input Prompt Length** | **12,048 tokens** | System logs + hidden Needle-in-a-Haystack secret key |
| **Peak GPU VRAM Used** | **4,052.38 MB (~3.96 GB)** | Includes model weights, KV cache, and fused activations (<17% of 24 GB GPU) |
| **Prefill + Generation Latency** | **1.98 seconds** (warm) / **2.88 seconds** (cold) | Full 12k-token prefill + autoregressive answer generation |
| **Retrieval Output** | `TITAN-4500-ADA` | 100% exact extraction accuracy |

## Conclusion

In this work, we designed, implemented, and evaluated a fused, IO-aware causal forward-attention kernel in OpenAI Triton that eliminates the quadratic $O(N^2)$ High-Bandwidth Memory (HBM) bottleneck of standard Transformer self-attention. By partitioning Query ($Q$), Key ($K$), and Value ($V$) tensors into $64 \times 64$ blocks inside fast on-chip SRAM and computing row-wise normalization via single-pass online softmax, the kernel reduces auxiliary attention memory complexity from quadratic $O(N^2)$ to linear $O(N)$ without sacrificing exact numerical precision.

Experimental evaluation on an NVIDIA RTX 4500 Ada Generation (24 GB) GPU confirmed exact FP16 numerical equivalence against the standard PyTorch baseline (maximum absolute error of `0.001953`). Across scaling benchmarks from $1,024$ to $65,536$ tokens, the custom Triton kernel achieved a **99.0% reduction in peak VRAM** (`336.12 MB` vs. `33,360.12 MB`) and a **204.6x latency speedup** (`13.574 ms` vs. `2,777.755 ms`) at $16,384$ tokens—completely avoiding the system RAM spill that degrades standard PyTorch performance—and scaled smoothly to $65,536$ tokens (`1,296.12 MB`, `217.831 ms`) where standard PyTorch encountered Out-of-Memory (`OOM`) failures. Furthermore, integrating native Grouped-Query Attention (GQA) pointer mapping enabled seamless drop-in execution inside `Qwen/Qwen2.5-1.5B-Instruct`, achieving 100% Needle-in-a-Haystack retrieval (`TITAN-4500-ADA`) across `12,048` tokens in `1.98 seconds` using only `4,052.38 MB` peak VRAM.


## Execution Screenshots

### 1. Kernel Verification & Scaling Benchmark (`run_experiment.py`)
![Kernel Benchmark Execution](../screenshot/Screenshot%202026-12-13%20060942.png)

### 2. Live GPU VRAM Monitoring (`nvidia-smi`)
![Live GPU Telemetry](../screenshot/Screenshot%202026-12-13%20061049.png)

### 3. Live `Qwen/Qwen2.5-1.5B-Instruct` 12k-Token Inference (`demo_llm.py`)
![Live LLM Needle-in-a-Haystack Demo](../screenshot/Screenshot%202026-12-13%20061123.png)

### 4. End-to-End Execution & System Utilization Summary
![Execution Summary](../screenshot/Screenshot%202026-12-13%20061529.png)

## Repository Structure

```text
PGC-Course_Project_memory-efficient-attention-kernel/
├── Memory-Efficient Attention Kernel/
│   ├── attention_kernel.py          # Core fused Triton tiled causal attention kernel (_fwd_kernel)
│   ├── run_experiment.py            # Numerical accuracy check & scaling benchmark (1k to 65k tokens)
│   ├── demo_llm.py                  # Live Qwen2.5-1.5B-Instruct GQA integration & Needle-in-a-Haystack demo
│   ├── benchmark_results.csv        # Raw VRAM (MB) and latency (ms) benchmark telemetry
│   ├── benchmark_results.png        # Side-by-side VRAM & latency comparison chart
│   └── README.md                    # Project documentation and experimental results
├── screenshot/
│   ├── Screenshot 2026-12-13 060942.png   # Kernel numerical verification & scaling benchmark execution
│   ├── Screenshot 2026-12-13 061049.png   # Live nvidia-smi & GPU VRAM telemetry during execution
│   ├── Screenshot 2026-12-13 061123.png   # Qwen2.5-1.5B-Instruct 12k-token Needle-in-a-Haystack output
│   └── Screenshot 2026-12-13 061529.png   # Hardware utilization & final benchmark summary
└── README.md                        # Root repository overview
