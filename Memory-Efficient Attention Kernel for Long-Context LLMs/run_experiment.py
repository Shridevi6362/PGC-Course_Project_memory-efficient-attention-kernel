
import math
import torch
import pandas as pd
import matplotlib.pyplot as plt
from attention_kernel import tiled_flash_attention

def standard_causal_attention(q, k, v):
    D = q.shape[-1]
    N = q.shape[-2]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
    mask = torch.triu(torch.ones((N, N), device=q.device, dtype=torch.bool), diagonal=1)
    scores.masked_fill_(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v)

def measure_fn(fn, q, k, v, warmup=3, rep=15):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    for _ in range(warmup):
        _ = fn(q, k, v)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    _ = fn(q, k, v)
    torch.cuda.synchronize()
    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(rep):
        _ = fn(q, k, v)
    end.record()
    torch.cuda.synchronize()
    avg_ms = start.elapsed_time(end) / rep
    return peak_mem_mb, avg_ms

print("=== 1. Numerical Correctness Verification ===")
B, H, N_test, D = 2, 8, 2048, 64
q = torch.randn((B, H, N_test, D), device="cuda", dtype=torch.float16)
k = torch.randn((B, H, N_test, D), device="cuda", dtype=torch.float16)
v = torch.randn((B, H, N_test, D), device="cuda", dtype=torch.float16)

ref_out = standard_causal_attention(q, k, v)
custom_out = tiled_flash_attention(q, k, v)
max_err = (ref_out - custom_out).abs().max().item()
print(f"Max Absolute Error (FP16): {max_err:.6f} -> Match: {torch.allclose(ref_out, custom_out, atol=1e-2, rtol=1e-2)}\n")

print("=== 2. Long-Context Memory & Latency Benchmark (RTX 4500 Ada 24GB) ===")
seq_lengths = [1024, 2048, 4096, 8192, 16384, 32768, 65536]
results = []

for seq_len in seq_lengths:
    q = torch.randn((1, 32, seq_len, 64), device="cuda", dtype=torch.float16)
    k = torch.randn((1, 32, seq_len, 64), device="cuda", dtype=torch.float16)
    v = torch.randn((1, 32, seq_len, 64), device="cuda", dtype=torch.float16)

    try:
        std_mem, std_ms = measure_fn(standard_causal_attention, q, k, v)
    except torch.cuda.OutOfMemoryError:
        std_mem, std_ms = None, None
        torch.cuda.empty_cache()

    try:
        cus_mem, cus_ms = measure_fn(tiled_flash_attention, q, k, v)
    except torch.cuda.OutOfMemoryError:
        cus_mem, cus_ms = None, None
        torch.cuda.empty_cache()

    results.append({
        "Seq_Len": seq_len,
        "Standard_Mem_MB": round(std_mem, 2) if std_mem else "OOM",
        "Custom_Mem_MB": round(cus_mem, 2) if cus_mem else "OOM",
        "Standard_Latency_ms": round(std_ms, 3) if std_ms else "OOM",
        "Custom_Latency_ms": round(cus_ms, 3) if cus_ms else "OOM",
    })
    print(results[-1])

df = pd.DataFrame(results)
df.to_csv("benchmark_results.csv", index=False)

valid_std = df[df["Standard_Mem_MB"] != "OOM"]
valid_cus = df[df["Custom_Mem_MB"] != "OOM"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(valid_std["Seq_Len"], valid_std["Standard_Mem_MB"], "r-o", label="Standard Attention O(NÂ²)")
ax1.plot(valid_cus["Seq_Len"], valid_cus["Custom_Mem_MB"], "g-s", label="Custom Tiled Kernel O(N)")
ax1.set_title("Peak GPU Memory vs. Sequence Length (RTX 4500 Ada)")
ax1.set_xlabel("Sequence Length (Tokens)")
ax1.set_ylabel("Peak Allocated VRAM (MB)")
ax1.legend()
ax1.grid(True, linestyle="--", alpha=0.6)

ax2.plot(valid_std["Seq_Len"], valid_std["Standard_Latency_ms"], "r-o", label="Standard Attention")
ax2.plot(valid_cus["Seq_Len"], valid_cus["Custom_Latency_ms"], "g-s", label="Custom Tiled Kernel")
ax2.set_title("Forward Pass Latency vs. Sequence Length")
ax2.set_xlabel("Sequence Length (Tokens)")
ax2.set_ylabel("Execution Time (ms)")
ax2.legend()
ax2.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.savefig("benchmark_results.png", dpi=300)
print("\nSaved benchmark_results.csv and benchmark_results.png!")
