# Playbook: TFLite Quantized Conformers & Speech Encoders

## Key Conventions & Pitfalls
1. **Time-Major Layout (`[T, B, D]`)**:
   - TFLite-converted Conformers often transpose `[B, T, D] -> [T, B, D]` right after frontend projection and transpose back before outputs.
   - Keep external `forward()` cleanly documented (or match 1-to-1 ONNX graph layout for the strict auditor).
2. **`com.microsoft::DynamicQuantizeMatMul` Bias Variants**:
   - Attention QKV/Out projections often pass `bias` as the 5th optional input of `DynamicQuantizeMatMul`.
   - FFN projections often place a trailing `Add(dqm_out, bias)` right after `DynamicQuantizeMatMul`.
   - `FunctionCallSite.extract_quantized_linears(recursive=True)` extracts both cleanly.
   - Export standalone checkpoints with `DynamicQuantizedLinear(..., simulate_dynamic_quant=True)` for ORT parity (Tier C stacked: `min_cosine >= 0.998, atol=0.5`), and expose `.to_float()` / `from_pretrained(..., dequantize=True)` for fine-tuning or float deployment.
3. **`SkipLayerNormalization` Output[3] Residual**:
   - Output[0] is normalized; output[3] is unnormalized `x + skip + bias`.
   - Use `SkipLayerNorm(..., return_residual=True)` when downstream blocks feed from output[3].
4. **Positional Embeddings & TFLite `SelectV2` Lowerings**:
   - Register positional bias / frequency buffers via `self.register_buffer(...)` and never call `.tolist()` on `target_shape` inside `forward()`.
   - Strip redundant `ff_mask_zero` (`(pad > 0) * 0.0`) inside internal blocks rather than polluting clean module constructors.
