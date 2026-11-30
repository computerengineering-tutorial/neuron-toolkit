# Playbook: Transformers, RoPE, GQA, MLA & KV-Cache Decoders

## Key Conventions & Pitfalls
1. **QKV Splitting & Head Merging**:
   - Use `SplitQKV` (`[B, T, 3*H*D] -> (Q, K, V)`) and `MergeHeads` (`[B, H, T, D] -> [B, T, H*D]`).
   - For Grouped-Query Attention (`MultiHeadAttention` / `GroupedQueryAttention` with `num_kv_heads < num_heads`), verify `repeat_interleave(num_heads // num_kv_heads, dim=-3)` matches ORT `GQA`.
2. **Rotary Position Embeddings (`RotaryEmbedding`)**:
   - Check `interleaved` attribute (adjacent pairs `[0, 1]` vs split halves `[:d/2]`, `[d/2:]`) and partial `rotary_embedding_dim`.
   - Use `RotaryEmbedding.from_call_site(call_site)` and register `freqs` / `cos_cache` / `sin_cache` as persistent buffers.
3. **Attention Masks (`AttentionKeyPaddingMask`) & SoftCap (`LogitsSoftCap`)**:
   - Avoid `torch.tensor(fill_value, device=...)` inside `forward()`; register fill scalars as non-persistent buffers (`register_buffer(..., persistent=False)`) so `torch.export` & `.to(device)` work seamlessly.
   - For Gemma2-style attention logit capping (`Div -> Tanh -> Mul`), use `LogitsSoftCap(cap)` or `ScaledDotProductAttention(softcap=cap)`.
4. **Autoregressive KV-Cache (`past_key_values` / `present`)**:
   - Use `detect_kv_cache_pairs(model)` to discover `Concat` or `ScatterND` cache updates.
   - Never mutate buffers in-place across inference calls without returning updated cache tensors.
5. **DeepSeek MLA (`MultiHeadLatentAttention`) & Differential Attention**:
   - Extract `kv_down`, `k_up`, `v_up` via `MultiHeadLatentAttention.from_call_site()`.
   - For SwiGLU/GeGLU FFNs (`RMSNorm -> gate_proj * silu(up_proj) -> down_proj`), use `FeedForwardSwiGLU`.
