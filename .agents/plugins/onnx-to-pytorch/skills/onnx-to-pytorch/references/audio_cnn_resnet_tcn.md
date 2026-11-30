# Playbook: Audio CNNs, ResNets & TCNs

## Key Conventions & Pitfalls
1. **`AudioLogMelCompressor` & Frontend Stems**:
   - Match dynamic range compression (`Clamp -> Div -> Log -> Div -> Mul -> Add -> Clamp`) via `AudioLogMelCompressor`.
   - Inspect 1D vs 2D spatial layout (`[B, C, F, T]` vs `[B, F, T]`). Use `Conv1d` when kernel weight rank is 3 (`[C_out, C_in/g, K]`), `Conv2d` when weight rank is 4.
2. **Asymmetric Padding & Causal Convolutions**:
   - ONNX `Conv` supports 4/6-element asymmetric `pads=[left, right]` or `[top, left, bottom, right]`. PyTorch `nn.Conv*` only accepts symmetric padding — emit `F.pad(x, (...))` before `nn.Conv*`!
   - `ConvWeights.to_module()` and `pytorch_codegen` handle asymmetric padding automatically.
3. **Norms (`BatchNormalization`, `GroupNormalization`)**:
   - Call `model.eval()` before verification so `BatchNorm` uses `running_mean` & `running_var` rather than batch statistics.
   - Parametric `FunctionProto`s (`ResidualBlock_*`) frequently pass `strides`, `pads`, `dilations`, `group` via `ref_attr_name`. Always inspect call sites with `FunctionCallSite.extract_convs()`.
4. **Static QDQ (`DequantizeLinear -> Conv / MatMul`)**:
   - Check `axis` on `DequantizeLinear` for per-channel output scales (`axis=0` for `Conv`). Use `StaticQuantizedConv2d` / `StaticQuantizedLinear` and expose `.to_float()` for float conversion.
5. **Axial Attention / Rearrangement**:
   - Avoid hardcoding `batch_size=1` in `AxialRearrange("freq_to_time")`; prefer passing explicit 4D `[B, T, F, C]` or dynamic `batch_size` inferred from input batch dimension.
