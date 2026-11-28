# 03. Stage 2: Macro-Block Synthesis Strategy

> **Navigation**: [INDEX](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/INDEX.md) | [01. Pipeline](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/01_pipeline_and_rewriter.md) | [02. Stage 1](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/02_stage1_canonicalization.md) | [04. Runtime](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/04_rules_runtime_verification.md)

Stage 2 (`src/neuron_toolkit/compiler/passes/synthesis/` + `signature_engine.py`) lifts canonicalized Stage 1 primitives into high-level attention, FFN, axial, transformer, vision, and audio macro-blocks.

---

## Universal Synthesis Protocol
Every Stage 2 pass adheres to a strict 5-step pattern:
1. **Anchor Discovery**: Locate the characteristic root/exit op(s) of a motif (e.g., `Softmax`/`Where` for SDPA, `TopK` for MoE, `Conv` for ViT/ResNet).
2. **Closed Subgraph Extraction**: `SubgraphRewriter.extract_closed_subgraph(anchors, stop_tensors, ...)` verifies zero intermediate tensor escapes (`is_closed == True`).
3. **Pure-ONNX Domain Discipline**:
   - **Standard ONNX (`""`) / ORT (`"com.microsoft"`)** when natively executable at `LATEST_OPSET` (Core ONNX `Attention` opset 25+, `RotaryEmbedding` opset 23+ for 4D X / 3D half-dim cos/sin, `Gelu`, `RMSNormalization`, `LayerNormalization`, `GroupNormalization`, `SkipLayerNormalization`, `ScaledSiLU`).
   - **`"neuron.functions"` `FunctionProto`s**: Every synthesized `FunctionProto` (`Linear`, `RotaryEmbedding` fallback, `GatedUnit`, `SoftmaxMatMul`, `ScaledDotProductAttention`, `LogitsSoftCap`, `MultiHeadLatentAttention_KVProjection`, `TensorRoute`, `AxialRearrange`, `FeedForward`, `FeedForwardSwiGLU`, `SpatialGatingUnit`, `HighwayBlock`, `MultiHeadAttention`, `GroupedQueryAttention`, `TransformerBlock`, `ResidualBlock`, `MoEBlock`, `MambaSSM`, `ShiftedWindowAttention`, `ViTPatchEmbedding`, etc.) is constructed purely with `onnx.helper` + `ensure_specialized_function_proto` or lifted via `canonicalize_subgraph_nodes`. Zero passes call `torch.onnx.export`.
4. **Polymorphic & Parametric Monomorphization**: Distinct subgraphs get distinct SHA-256 suffixes via `compute_subgraph_fingerprint`, while structurally identical blocks differing only in whitelisted op attributes can share a single parametric `FunctionProto` via `_parameterize_subgraph_for_function` (`ref_attr_name`).
5. **Topological Replacement**: Commit edits strictly via `SubgraphRewriter.replace_nodes_topologically` (`id(node)` drop + `toposort_graph` + `ensure_model_latest_opset`).

---

## 1. `AttentionSynthesizer` (`attention_synthesizer.py`)
- **`apply_rope_fusion`**: Matches standard and interleaved `Split/Slice -> Neg -> Concat -> Mul(Cos/Sin) -> Add` (including partial head dimensions) and traces back through cos/sin cache slicing (`_find_base_frequency_tensor`).
  - **Core ONNX Adapter**: Automatically lowers 3-input 4D `x` + 3D half-dim `cos`/`sin` calls directly to Core ONNX `RotaryEmbedding` (`domain=""`, opset 23+, with optional `rotary_embedding_dim` attribute for partial RoPE).
  - **Fallback**: Emits a pure-ONNX `neuron.functions::RotaryEmbedding` `FunctionProto` for non-4D/2-input variants.
- **`apply_gemma2_softcapping_fusion`**: Matches `scores / cap -> Tanh -> * cap` (`LogitsSoftCap`).
- **`apply_deepseek_mla_fusion`**: Detects low-rank KV latent projections (`MultiHeadLatentAttention_KVProjection`).
- **`apply_gated_unit_fusion`**: Matches `Sigmoid -> Mul` gating (`GatedUnit`).
- **`apply_softmax_matmul_fusion`**: Fuses `Softmax -> MatMul` (`SoftmaxMatMul`).
- **`apply_scaled_dot_product_attention_fusion`**: Matches `MatMul(Q, K^T) -> Div/Mul -> [Add/Where] -> Softmax -> MatMul(_, V)` into Core ONNX `Attention` (`modern_onnx`, 4D QKV) or `neuron.functions::ScaledDotProductAttention`.
- **`apply_packed_mha_to_ms_attention`**: Collapses PyTorch `nn.MHA` packed-QKV boilerplate (`Transpose([1,0,2]) -> Linear(W_qkv, B_qkv) -> Shape/Slice/Concat/Reshape/Unsqueeze/Transpose/Squeeze -> Gather*3 -> Reshape/Transpose/Reshape -> ai.onnx::Attention -> Merge -> Linear(Out) -> Reshape/Transpose`) directly into `com.microsoft::Attention(X, W_qkv, B_qkv, ..., attention_bias)` + `Linear(Out)` (with automatic 4D `[B, H|1, 1, S]` -> `[B, H|1, S, S]` mask expansion).
- **`apply_split_qkv_fusion` & `apply_merge_heads_fusion`**: Fuses `Reshape -> Transpose -> Unbind` (`SplitQKV`) and rank-aware `Transpose -> Reshape` (`MergeHeads`).
- **`apply_gated_attention_fusion`**: Composes Gated Attention blocks.

---

## 2. `FeedForwardSynthesizer` (`feedforward_synthesizer.py`)
- **`apply_feedforward_fusion`**: Fuses `Norm -> Linear -> Gelu/Act -> Linear` into fingerprinted `neuron.functions::FeedForward` using pure-ONNX internal `_emit_act_nodes` helpers.
- **`apply_feedforward_swiglu_fusion`**: Fuses LLaMA-style gated FFN (`SwiGLU`, `GeGLU`, `ReGLU`) into `neuron.functions::FeedForwardSwiGLU`.

---

## 3. `AxialSynthesizer` (`axial_synthesizer.py`)
- **`apply_index_tensor_routing`**: Fuses `Gather` + dynamic `Slice` chains into monomorphized `TensorRoute` (with `keepdims` parity).
- **`apply_unbind_fusion`**: Fuses `Split -> Squeeze*` into `Unbind`.
- **`apply_axial_rearrange_fusion`**: Fuses Conformer/DiT rearrangements into `AxialRearrange`.

---

## 4. Modular `MacroBlockSynthesizer` (`macro_block_synthesizer.py`)
`MacroBlockSynthesizer` mixes in **`_TransformerMacroMixin`** (`transformer_macro_synthesizer.py`) and **`_VisionAudioMacroMixin`** (`vision_audio_synthesizer.py`) and orchestrates passes in **macro-to-micro order**:

1. **Quantized Linear & Declarative Synthesis JSON Rules**:
   - `apply_dynamic_quant_linear_fusion` (`DynamicQuantizeLinear -> DequantizeLinear -> MatMul [-> Add]`).
   - `run_declarative_json_rules(..., phase="synthesis")` (TFLite quantized linear/FFN, TFLite QDQ Conv/Add/GAP, TFLite relative attention & sinusoidal positional embeddings).
2. **`_TransformerMacroMixin` (`transformer_macro_synthesizer.py`)**:
   - `apply_transformer_encoder_layer_fusion` (cross-framework `TransformerBlock` via reachability + closed subgraph extraction)
   - `apply_parallel_transformer_block_fusion`, `apply_mha_composite_fusion`, `apply_gated_mha_composite_fusion`, `apply_grouped_query_attention_fusion`
   - `apply_moe_fusion` (`MoEBlock`), `apply_differential_attention_fusion`, `apply_deepseek_mla_macro_fusion`, `apply_attention_key_padding_mask_fusion`
   - `apply_transformer_block_composite_fusion` (composes synthesized MHA + FeedForward into `TransformerBlock`).
3. **`_VisionAudioMacroMixin` (`vision_audio_synthesizer.py`)**:
   - `apply_preactivation_resnet_fusion` (`ResidualBlock`; supports `parametric=context.options.get("collapse_parametric_functions", True)` via `_parameterize_subgraph_for_function` so multiple ResNet stages collapse into a single `FunctionProto`)
   - `apply_squeeze_excitation_fusion`, `apply_shifted_window_attention_fusion`, `apply_mamba_ssm_fusion`, `apply_vit_patch_embedding_fusion`, `apply_audio_logmel_compressor_fusion`, `apply_multi_task_audio_head_fusion`.
4. **Core General/MLP Macros (`macro_block_synthesizer.py`)**:
   - `apply_multi_field_embedding_fusion`, `apply_deep_mlp_norm_act_fusion`, `apply_spatial_gating_unit_fusion`, `apply_highway_block_fusion`, `apply_sequence_classifier_head_fusion`.

---

## 5. `SignatureEngine` (`architectures/signature_engine.py`)
Declarative catalog (`block_signatures.json`) for topological motif discovery across ONNX DAGs.
