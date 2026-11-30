# Playbook: Vision, Multimodal & Control-Flow Models

## Key Conventions & Pitfalls
1. **Layout (NCHW vs NHWC)**:
   - ONNX `Conv`, `BatchNormalization`, `MaxPool`, `AveragePool` operate in NCHW `[B, C, H, W]`, whereas TFLite-converted vision/ViT branches often insert `Transpose(0, 2, 3, 1)` around LayerNorm or Linear heads.
   - Keep natural PyTorch rank (`[B, C, H, W]` or `[B, N, D]`) and collapse trivial consecutive `Transpose`/`Reshape` chains via `micro-resimplify`.
2. **Vision Building Blocks**:
   - **Patchify stems**: Use `ViTPatchEmbedding` (`Conv2d` stride=patch_size -> flatten(2).transpose(1, 2) + optional `cls_token` / `pos_embed`).
   - **Windowed attention**: Use `ShiftedWindowAttention` for cyclic shifts & window partitioning/reversing.
   - **Channel attention**: Use `SqueezeExcitation` for `GAP -> FC1 -> ReLU -> FC2 -> Sigmoid -> Mul`.
   - **Spatial gating / ResNets**: Use `SpatialGatingUnit`, `ResidualBlock`, `HighwayBlock`.
3. **Static Quantized Vision Models (`QDQ` / `QLinearConv`)**:
   - Use `extract_top_level_static_quantized_convs()` + `StaticQuantizedConv2d` (supports per-channel `axis=0` scale/zero-point).
   - Provide `.to_float()` / `from_pretrained(..., dequantize=True)` to fold into standard `nn.Conv2d`.
4. **ONNX Control Flow (`If`, `Loop`, `Scan`) & `>2GB` Models**:
   - Inspect branches using `overview --expand-subgraphs` and `inspect-top --stage 0 --expand-subgraphs`.
   - For huge checkpoints (`>2GB`), load graph topology with `load_external_data=False` / `LazyTensorMap.tensor_shape()` without materializing multi-GB buffers into RAM unnecessarily.
