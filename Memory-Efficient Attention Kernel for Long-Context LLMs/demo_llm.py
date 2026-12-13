import time
import torch
import triton
import triton.language as tl
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# 1. GQA-Compatible Tiled FlashAttention Kernel (supports H_q != H_kv and D=64/128)
@triton.jit
def _gqa_fwd_kernel(
    Q, K, V, Out,
    stride_qb, stride_qh, stride_qm, stride_qk,
    stride_kb, stride_kh, stride_kn, stride_kk,
    stride_vb, stride_vh, stride_vn, stride_vk,
    stride_ob, stride_oh, stride_om, stride_ok,
    N_CTX, sm_scale, n_rep,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_DMODEL: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    off_kv_hz = off_hz // n_rep

    q_offset = off_hz * stride_qh
    k_offset = off_kv_hz * stride_kh
    v_offset = off_kv_hz * stride_vh
    o_offset = off_hz * stride_oh

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_DMODEL)

    q_ptrs = Q + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q_mask = offs_m[:, None] < N_CTX
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DMODEL], dtype=tl.float32)

    hi = tl.minimum((start_m + 1) * BLOCK_M, N_CTX)

    for start_n in range(0, hi, BLOCK_N):
        cols = start_n + offs_n
        k_mask = cols[None, :] < N_CTX

        k_ptrs = K + k_offset + cols[None, :] * stride_kn + offs_d[:, None] * stride_kk
        k = tl.load(k_ptrs, mask=k_mask, other=0.0)

        qk = tl.dot(q, k) * sm_scale
        causal_mask = offs_m[:, None] >= cols[None, :]
        qk = tl.where(causal_mask & k_mask, qk, float("-inf"))

        m_ij = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]

        v_ptrs = V + v_offset + cols[:, None] * stride_vn + offs_d[None, :] * stride_vk
        v = tl.load(v_ptrs, mask=cols[:, None] < N_CTX, other=0.0)
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_ptrs = Out + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=q_mask)

def custom_gqa_attention(module, query, key, value, attention_mask=None, scaling=None, **kwargs):
    B, H_q, N_q, D = query.shape
    _, H_kv, N_kv, _ = key.shape
    if N_q == N_kv and N_q > 1:
        out = torch.empty_like(query)
        sm_scale = scaling if scaling is not None else (1.0 / (D ** 0.5))
        n_rep = H_q // H_kv
        BLOCK_M, BLOCK_N = 64, 64
        grid = (triton.cdiv(N_q, BLOCK_M), B * H_q)
        _gqa_fwd_kernel[grid](
            query, key, value, out,
            query.stride(0), query.stride(1), query.stride(2), query.stride(3),
            key.stride(0), key.stride(1), key.stride(2), key.stride(3),
            value.stride(0), value.stride(1), value.stride(2), value.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            N_q, sm_scale, n_rep,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_DMODEL=D,
        )
        return out.transpose(1, 2).contiguous(), None
    k_rep = key.repeat_interleave(H_q // H_kv, dim=1)
    v_rep = value.repeat_interleave(H_q // H_kv, dim=1)
    attn = torch.nn.functional.scaled_dot_product_attention(query, k_rep, v_rep, is_causal=False)
    return attn.transpose(1, 2).contiguous(), None

def main():
    ALL_ATTENTION_FUNCTIONS["custom_triton"] = custom_gqa_attention

    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"Loading {model_id} with custom_triton attention kernel...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        device_map="cuda",
        attn_implementation="custom_triton",
    )

    filler = "System log entry: All GPU memory bandwidth subsystems operating within nominal thermal thresholds. " * 750
    needle = "\n[CONFIDENTIAL PROJECT CODE: TITAN-4500-ADA]\n"
    prompt = (
        f"<|im_start|>user\nRead the logs below and extract the exact confidential project code.\n\n"
        f"{filler[:len(filler)//2]}{needle}{filler[len(filler)//2:]}\n\n"
        f"What is the exact confidential project code?<|im_end|>\n<|im_start|>assistant\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    print(f"Input Context Length: {inputs['input_ids'].shape[1]} tokens")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=30, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.time() - t0
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)

    answer = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Peak VRAM Used: {peak_vram:.2f} MB | Prefill + Generation Time: {elapsed:.2f}s")
    print(f"Model Output: {answer.strip()}")

if __name__ == "__main__":
    main()