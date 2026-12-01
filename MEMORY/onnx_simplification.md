# ONNX Simplification Architecture & Approach (`neuron-toolkit`)

This document captures the complete architecture, design principles, entry points, and implementation details of ONNX simplification in `neuron-toolkit` so any Agentic AI can understand and extend it. For deep module-level implementation details, start at [architecture/INDEX.md](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/INDEX.md).

---

## 1. High-Level Overview & Entry Points

ONNX simplification in `neuron-toolkit` is powered by a **3-Stage Universal Compiler Pipeline** (`neuron_toolkit.compiler`) that canonicalizes low-level ops, executes declarative JSON rewrites, synthesizes high-level macro-blocks, optimizes internal `FunctionProto` bodies, and exports validated ONNX models.

### Primary Entry Points
- **One-line API**: `NeuronCompiler.compile(model, rule_ids=None, options=None)` and targeted `NeuronCompiler.micro_resimplify(model, rule_ids=None, custom_rules=None, max_fixed_point_iters=2)` (also exposed via `NeuronGraph.resimplify(...)`)
- **Fine-grained Driver**: `OptimizationPipeline().run(target, context=CompilerContext(...))` (in `src/neuron_toolkit/compiler/pipeline.py`)
- **Batch CLI Tool**: `tools/simplify_dir.py` — recursively scans `*.onnx` (excluding `*_simplified.onnx`), runs `NeuronGraph.load()` → `NeuronCompiler.compile(graph, options={"target": args.target})` → `onnx.save()` → `graph.cross_verify(compiled, trials=..., seed=...)`, with `--json`, `--trials`, `--seed`, and `--target [standard|ort_quantized]` flags.
- **Declarative Rules & Validator**: `JSONRuleEngine` (`src/neuron_toolkit/rules/engine.py`) orchestrates 63 built-in JSON rules (`src/neuron_toolkit/rules/definitions/*.json`) across pipeline phases (`canonicalization`, `synthesis`, `post_macro`) plus user-authored custom `JSONRule`s. Schema and synthetic execution are validated via `tools/validate_rules.py --strict`.

---

## 2. Core Architecture: 3-Stage Pipeline + Fixed-Point Loop

```
Input (onnx.ModelProto | NeuronGraph)
  │
  ▼  ensure_model_latest_opset(model) + clone_model_preserving_external(model)
┌──────────────────────────────────────────────────────────────────────────────────┐
│ ITERATIVE FIXED-POINT LOOP (max_fixed_point_iters = 5)                           │
│                                                                                  │
│  Signature = (|V|, tuple(op_type), tuple(first_output))                          │
│                                                                                  │
│  ┌────────────────────────────────────────────────────────────────────────────┐  │
│  │ STAGE 1: MICRO-CANONICALIZATION                                            │  │
│  │  1. GraphAnalysisContext + SymbolicShapeEngine (opset-aware shape infer)   │  │
│  │  2. StaticFolder (deterministic folding + numpy Range fallback)            │  │
│  │  3. EGraphCanonicalizer (bounded equality saturation)                      │  │
│  │  4. ShapeCanonicalizer (Cast init/TFLite INT64<->INT32 chains)             │  │
│  │  5. NormCanonicalizer.apply_conv_bn_folding (Conv + BN inference folding)  │  │
│  │  6. ActivationCanonicalizer (Softmax, ERF/Tanh GELU, SiLU, HardSwish, etc.)│  │
│  │  7. NormCanonicalizer (GroupNorm, LayerNorm, RMSNorm)                      │  │
│  │  8. Declarative JSON Rules (phase="canonicalization")                      │  │
│  │  9. AxialSynthesizer.apply_index_tensor_routing & Shape/Layout/Algebraic   │  │
│  └─────────────────────────────────────┬──────────────────────────────────────┘  │
│                                        ▼                                         │
│  ┌────────────────────────────────────────────────────────────────────────────┐  │
│  │ STAGE 2: MACRO-BLOCK SYNTHESIS & GRAPH CLEANSING                           │  │
│  │  1. AttentionSynthesizer (RoPE -> Core ONNX/Fn, SoftCap, MLA, GatedUnit,   │  │
│  │     SoftmaxMatMul, SDPA, MergeHeads, SplitQKV, GatedAttention)             │  │
│  │  2. StaticFolder.apply_identity_scatter_nd_folding                         │  │
│  │  3. MathCanonicalizer.apply_linear_fusion + FeedForwardSynthesizer         │  │
│  │  4. AxialSynthesizer (AxialRearrange, Unbind)                              │  │
│  │  5. MacroBlockSynthesizer (+ _TransformerMacroMixin & _VisionAudioMixin,   │  │
│  │     including phase="synthesis" & phase="post_macro" declarative rules)    │  │
│  │  6. NormCanonicalizer.apply_skip_norm_fusion                               │  │
│  │  7. optimize_function_bodies() + FunctionProto deduplication               │  │
│  │  8. CSE (incl. sym_values) -> ContinuousMathCollapse -> DCE                │  │
│  └─────────────────────────────────────┬──────────────────────────────────────┘  │
│                                        ▼                                         │
│  Exit early if post-iteration Signature == pre-iteration Signature               │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: TARGET EXPORT (OnnxExporter / PyTorchExporter)                          │
│  - Optional target="ort_quantized" (QuantizedLinear -> DynamicQuantizeMatMul)    │
│  - Optional strip of custom.pytorch stubs (emit_primitive_functions=False)       │
│  - prune_unused_functions() + toposort_graph() + _align_ir_version_to_opset()    │
│  - Final onnx.shape_inference + SymbolicShapeEngine value_info backfill          │
│  - Supports >2GB external tensor serialization (save_as_external_data)           │
└──────────────────────────────────────────────────────────────────────────────────┘
```

### Key Design Mechanisms
1. **Dynamic Opset Probing (`LATEST_OPSET` & `_align_ir_version_to_opset` in `compiler/base.py`)**:
   - `_resolve_latest_opset()` probes `onnx.defs.onnx_opset_version()` downward to `18` against `onnxruntime.InferenceSession` so compiled models target the highest mutually supported opset (e.g., opset `27` when `onnx` and `onnxruntime` both accept it).
   - `_align_ir_version_to_opset(model, opset_ver)` upgrades `model.ir_version` cleanly (`>=11` for opset 23+, `>=10` for 21+, `>=9` for 19+, `>=8` otherwise).
   - `ensure_model_latest_opset(model)` normalizes standard domains (`""` / `"ai.onnx"`) to `LATEST_OPSET` and auto-registers used custom domains across `model.graph.node` and `model.functions`.
2. **Pure-ONNX Synthesis (Zero `torch.onnx.export` in Compiler Passes)**:
   - Every compiler canonicalization and synthesis pass constructs `FunctionProto` bodies directly via `onnx.helper` + `ensure_specialized_function_proto` (or canonicalized matched subgraph lifting via `canonicalize_subgraph_nodes`).
   - `compiler/function_builder.py` (`attach_pytorch_function_proto`) is strictly deprecated and unused by all passes.
3. **>2GB External Tensor Data Preservation**:
   - `is_external_tensor` and `clone_model_preserving_external` (`compiler/base.py`) guard cloning, shape inference, constant folding, and export (`save_as_external_data=True`) when `EXTERNAL` tensors or `>=512MB–1.8GB` payloads are present.
4. **Fixed-Point Convergence (`OptimizationPipeline.run`)**:
   - Loops up to `max_fixed_point_iters` (default `5`, or `1` with `options={"enable_fixed_point": False}`), exiting early when topological signature `(len(nodes), op_types, outputs)` stabilizes.
5. **Selective Pass Filtering (`CompilerContext.should_run`)**:
   - Filters passes and JSON rules by normalized base ID (stripping suffixes such as `_canonicalization`, `_fusion`, `_folding`, `_elimination`, `_projection`, `_cancellation`, `_collapse`) while isolating `skip_*` rules and generic tokens (`custom`, `pytorch`, `add`, `mul`, `sub`, `div`, `block`, `layer`, `unit`).

---

## 3. Domain & Lowering Discipline

`neuron-toolkit` enforces strict separation between native ONNX/ORT ops, expandable `"neuron.functions"` composite `FunctionProto`s, and rare atomic `"custom.pytorch"` fallback kernels:

| Layer | Domain | Purpose | Examples |
| :--- | :--- | :--- | :--- |
| **Standard ONNX** | `""` / `"ai.onnx"` | Native ORT-executable ops at `LATEST_OPSET` | `LayerNormalization`, `GroupNormalization`, `RMSNormalization`, `RotaryEmbedding` (opset 23+, 4D X / 3D half-dim cos/sin), `Gelu`, `HardSwish`, `Mish`, `Softmax`, `Attention` (opset 25+) |
| **Microsoft ORT** | `"com.microsoft"` | Native ORT contrib kernels & `ort_quantized` target | `ScaledSiLU`, `SkipLayerNormalization`, `SkipSimplifiedLayerNormalization`, `DynamicQuantizeMatMul` |
| **Composite Modules** | `"neuron.functions"` | Expandable pure-ONNX `FunctionProto` modules (monomorphized via SHA-256 fingerprint or parameterized via `ref_attr_name`) | `Linear`, `Relu6`, `RotaryEmbedding` (fallback), `ScaledDotProductAttention`, `MergeHeads`, `SplitQKV`, `LogitsSoftCap`, `AxialRearrange`, `TensorRoute`, `Unbind`, `QuantizedLinear*`, `FeedForward`, `FeedForwardSwiGLU`, `MultiHeadAttention`, `GroupedQueryAttention`, `TransformerBlock`, `ResidualBlock` (parametric), `MoEBlock`, `MambaSSM`, `ShiftedWindowAttention`, `ViTPatchEmbedding`, `MultiHeadLatentAttention` |
| **Atomic Fallback** | `"custom.pytorch"` | Rare fallback kernels executed by `OpRegistry` (stripped if `emit_primitive_functions=False`) | Used selectively in legacy/fallback paths (e.g., `mode == "custom_pytorch"` or specialized kernels not yet lowered to standard/`neuron.functions`) |

- **Commutative & Parametric Fingerprinting (`architectures/fingerprint.py`)**:
  - `canonical_toposort_nodes` breaks topological ties deterministically via `_node_attr_sort_key`.
  - `compute_subgraph_fingerprint` sorts operands on 2-input `_COMMUTATIVE_OPS` (`Add`, `Mul`, `And`, `Or`, `Xor`, `Equal`, `Min`, `Max`, `Bitwise*`) so operand swaps produce identical hashes.
  - `_parameterize_subgraph_for_function` (`compiler/rewriter.py`, controlled by `options={"collapse_parametric_functions": True}`) lifts attributes (`Conv`, `Cast`, `Transpose`, `Softmax`, `ReduceMean`, `ReduceSum`, etc.) onto `ref_attr_name` parameters so structurally identical blocks (like `ResidualBlock`s with different strides/channels) share a single `FunctionProto`.

---

## 4. Stage 1: Micro-Canonicalization Passes

Located in `src/neuron_toolkit/compiler/passes/canonicalization/` + `compiler/symbolic_shape.py`:

- **`SymbolicShapeEngine` (`symbolic_shape.py`)**: Propagates concrete integers and symbolic tokens (`sym_{idx}_{ax}`) plus 1D shape vector values (`sym_values`) through `Shape`, `Gather`, `Slice` (clearing dynamic slice axes so static cache dims never leak), `Concat`, `Transpose`, `Reshape`, `Linear`, `Conv`, and broadcasts. Feeds `GraphAnalysisContext` and final `value_info` backfill.
- **`StaticFolder` (`static_folder.py`)**: Evaluates deterministic constant sub-DAGs via `onnx.reference.ReferenceEvaluator` (with numpy `Range` fallback for empty/edge ranges) and eliminates identity `ScatterND` cache updates. Blacklists `NON_DETERMINISTIC_OPS` (`RandomUniform*`, `RandomNormal*`, `Bernoulli`, `Multinomial`, `Dropout`, `Unique`).
- **`EGraphCanonicalizer` (`egraph_canonicalizer.py`)**: Runs bounded E-Graph equality saturation (`IdentityRule`, `DivReciprocalRule`, `DoubleUnaryRule`) with scalar-broadcast and `DynamicQuantizeLinear` precision guards.
- **`ShapeCanonicalizer` (`shape_canonicalizer.py`)**:
  - `apply_cast_initializer_folding`, `apply_tflite_shape_cast_elimination` (`INT64 -> INT32 -> ... -> INT64` TFLite shape chains), `apply_redundant_cast_elimination`.
  - `apply_identity_elimination`, `apply_transpose_cancellation`, `apply_reshape_collapsing`, `apply_squeeze_unsqueeze_cancellation`, `apply_pad_conv_fusion`.
  - `apply_algebraic_structure_cleanup`: flattens nested `Concat`, collapses 1-input `Concat -> Identity`, eliminates eval `Dropout`, no-op `Pad`/`Slice`, static `Where`, static `Gather(Concat/Shape)`, and concrete `Shape -> Constant`.
  - `apply_common_subexpression_elimination` (also aliases identical `sym_values` shape expressions and `Cos`/`Sin`/`Sqrt`/`Reciprocal`/`Reshape`/`Transpose`/`Expand`/`Equal`/`Not`), `apply_dead_code_elimination`, `prune_unused_functions`, and `optimize_function_bodies` (simplifies internal `FunctionProto` graphs and deduplicates identical defs).
- **`ActivationCanonicalizer` (`activation_canonicalizer.py`)**: Fuses ERF/Tanh GELU (`Gelu`), SiLU (`com.microsoft::ScaledSiLU`), HardSwish (`HardSwish`), Mish (`Mish`), Softmax (`Softmax`), and Relu6 (`Clip(0, 6)` or pure-ONNX `neuron.functions::Relu6`).
- **`NormCanonicalizer` (`norm_canonicalizer.py`)**: Folds inference `Conv + BatchNormalization` (`apply_conv_bn_folding`, gated by `fold_conv_bn=True`) and fuses `GroupNormalization`, `RMSNormalization`, `LayerNormalization`, and `com.microsoft::SkipLayerNormalization`/`SkipSimplifiedLayerNormalization`.
- **`MathCanonicalizer` (`math_canonicalizer.py`)**: Fuses `MatMul + Add`/`Gemm` into pure-ONNX `neuron.functions::Linear`, folds `Mul(x, Reciprocal(v)) -> Div(x, v)`, and collapses constant math chains.

---

## 5. Stage 2: Macro-Block Synthesis Passes

Located in `src/neuron_toolkit/compiler/passes/synthesis/` and backed by `SubgraphRewriter` (`id(node)` tracking + closed-subgraph BFS):

- **`AttentionSynthesizer`**: Fuses RoPE (`apply_rope_fusion` -> Core ONNX `RotaryEmbedding` opset 23+ when 4D X + 3D half-dim cos/sin, else pure-ONNX `neuron.functions::RotaryEmbedding`, incl. partial `rotary_embedding_dim`), `LogitsSoftCap`, `MultiHeadLatentAttention_KVProjection`, `GatedUnit`, `SoftmaxMatMul`, `ScaledDotProductAttention` (or Core ONNX `Attention`), `SplitQKV`, `MergeHeads`, and `GatedAttention`.
- **`FeedForwardSynthesizer`**: Fuses `FeedForward` and gated `FeedForwardSwiGLU`/`GeGLU`/`ReGLU` (`neuron.functions`) with pure-ONNX helper builders.
- **`AxialSynthesizer`**: Fuses `TensorRoute`, `Unbind`, and `AxialRearrange`.
- **`MacroBlockSynthesizer` (+ `_TransformerMacroMixin` in `transformer_macro_synthesizer.py` & `_VisionAudioMacroMixin` in `vision_audio_synthesizer.py`)**:
  - Executes `DynamicQuantLinear`, declarative `phase="synthesis"` JSON rules (including TFLite QDQ `Conv`/`Add`/`GAP`, quantized FFN/Linear, relative attention, sinusoidal pos emb), Transformer/Attention macros (`TransformerBlock`, `ParallelTransformerBlock`, `MultiHeadAttention`, `GroupedQueryAttention`, `MoEBlock`, `DifferentialAttention`, `MultiHeadLatentAttention`, `AttentionKeyPaddingMask`), Vision/Audio/SSM macros (`ResidualBlock` with parametric collapsing, `SqueezeExcitation`, `ViTPatchEmbedding`, `ShiftedWindowAttention`, `MambaSSM`, `AudioLogMelCompressor`, `MultiTaskDecoderHead`), General MLP/Embedding macros (`DeepMLP_Norm_Act`, `SpatialGatingUnit`, `HighwayBlock`, `MultiFieldEmbedding`, `SequenceClassifierHead`), and `phase="post_macro"` JSON rules.

---

## 6. Stage 3: Target Export, Runtime & Cross-Verification

- **`OnnxExporter` (`compiler/exporters/onnx_exporter.py`)**:
  - Supports `options={"target": "ort_quantized"}` lowering `neuron.functions::QuantizedLinear*` to `com.microsoft::DynamicQuantizeMatMul`.
  - Strips `"custom.pytorch"` functions if `emit_primitive_functions=False`, runs `prune_unused_functions`, `toposort_graph`, `ensure_model_latest_opset`, aligns function opset imports, runs final `onnx.shape_inference` + `SymbolicShapeEngine` `value_info` backfill, attaches compiler metadata, validates with `onnx.checker.check_model`, and writes large models via `save_as_external_data=True`.
- **`HybridRunner` (`runtime/runner.py`)**: Iteratively inlines hybrid `"neuron.functions"` containing `"custom.pytorch"` ops inside an internal execution copy, partitions ORT vs PyTorch stages topologically, and caches ORT sessions by `(dtype_sig, rank_sig)`.
- **`CrossVerifier` (`runtime/cross_verifier.py`)**:
  - Compares original model on ORT against simplified model on `HybridRunner` across configurable `trials` & `seed`.
  - Delegates safe `Gather`/`OneHot` index bounds, `Where` masks, and spatial minimum shape inference to `eval.input_specs.infer_model_input_specs`, adapts dynamic quantization tolerances when `DynamicQuantizeLinear`/`QuantizeLinear` is present, and reports `Original Nodes`, `Simplified Nodes`, `Function Modules`, `neuron.functions Sum`, `Actual Nodes (Exp.)`, and per-block breakdown (`function_def_details`).
- **`PyTorchExporter` & 3-File Codegen (`compiler/exporters/pytorch_exporter.py`, `pytorch_codegen.py`)**:
  - Exports compiled ONNX models either as an executable `HybridRunner` (`PyTorchRunner`) or as a standalone 3-file PyTorch project (`<model>.py`, `<model>_onnx_loader.py`, `test_<model>_parity.py`) verified by `eval.auditor` (see [architecture/05_pytorch_reconstruction_and_eval.md](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/05_pytorch_reconstruction_and_eval.md)).
