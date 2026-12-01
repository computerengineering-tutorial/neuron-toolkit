# 01. Pipeline, Rewriter, Fingerprinting & Exporter Strategy

> **Navigation**: [INDEX](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/INDEX.md) | [02. Stage 1](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/02_stage1_canonicalization.md) | [03. Stage 2](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/03_stage2_synthesis.md) | [04. Runtime](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/04_rules_runtime_verification.md)

---

## 1. Dynamic Opset Probing, IR Alignment & Context (`compiler/base.py`)

### Opset Probing (`_resolve_latest_opset` & `LATEST_OPSET`) and IR Alignment
The `onnx` package can expose newer opsets (e.g., 28) than the installed `onnxruntime` binary supports (e.g., 27). Blindly setting opset too high breaks `InferenceSession` creation during folding and verification.
- **`_resolve_latest_opset()`**: Walks downward from `onnx.defs.onnx_opset_version()` to `18`, builds a 1-node `DequantizeLinear` probe model, and instantiates `ort.InferenceSession` on CPU. The highest mutually supported version becomes `LATEST_OPSET` (fallback `min(onnx_max, 23)`).
- **`_align_ir_version_to_opset(model, opset_ver)`**: Ensures `model.ir_version` meets minimum ONNX requirements (`11` for opset 23+, `10` for 21+, `9` for 19+, `8` otherwise, clamped to `onnx.IR_VERSION`).
- **`ensure_model_latest_opset(model)`**: Upgrades `""` / `"ai.onnx"` to `LATEST_OPSET`, aligns `ir_version`, and scans `model.graph.node`, `model.functions`, and function bodies to auto-register every custom domain (`"neuron.functions"`, `"custom.pytorch"`, `"com.microsoft"`, etc.) at version `1`.

### >2GB External Tensor Data Protection
- **`is_external_tensor(tensor)`**: Checks `tensor.data_location == onnx.TensorProto.EXTERNAL`.
- **`clone_model_preserving_external(model)`**: Uses `ModelProto.CopyFrom()` instead of `copy.deepcopy()` when external tensors are present or `model.ByteSize() >= 512_000_000` so external buffer descriptors are preserved safely.

### Pass Filtering & Shared State (`CompilerContext` & `Pass`)
- **`CompilerContext`** stores `mode` (default `"function_proto"`), `custom_domain`, `function_domain`, `max_fixed_point_iters` (default `5`), `rule_ids`, `applied_passes`, `stats`, `options`, and `analysis` (`GraphAnalysisContext`).
- **Useful `options` keys**:
  - `"enable_fixed_point"` (`bool`, default `True`), `"max_fixed_point_iters"` (`int`, default `5`)
  - `"enable_shape_inference"` (`bool`, default `True`)
  - `"fold_conv_bn"` (`bool`, default `True`)
  - `"optimize_function_bodies"` (`bool`, default `True`)
  - `"collapse_parametric_functions"` (`bool`, default `True`)
  - `"emit_primitive_functions"` (`bool`, default `True`)
  - `"target"` (`"standard"` or `"ort_quantized"`)
  - `"infer_final_shapes"` (`bool`, default `True`)
  - `"save_as_external_data"` (`bool`, default `False`)
- **`should_run(rule_or_pass_id)`**: Normalizes IDs by stripping suffixes (`_canonicalization`, `_fusion`, `_folding`, `_elimination`, `_projection`, `_cancellation`, `_collapse`), isolates `skip_*` rules from non-skip targets, and excludes generic tokens (`custom`, `pytorch`, `add`, `mul`, `sub`, `div`, `block`, `layer`, `unit`) from accidental partial matches.

---

## 2. 3-Stage Pipeline & Fixed-Point Convergence (`compiler/pipeline.py`)

### Pipeline Execution Order (`OptimizationPipeline.run`)
1. **Model Isolation**: Clones input via `clone_model_preserving_external`, then calls `ensure_model_latest_opset`.
2. **Pre-Iteration Signature**: Captures `(len(nodes), tuple(op_type), tuple(first_output))`.
3. **Stage 1 (Micro-Canonicalization)** inside fixed-point loop:
   - Lazily populates `GraphAnalysisContext` + `SymbolicShapeEngine` on iteration 0 (`enable_shape_inference=True`).
   - `StaticFolder.apply_static_subgraph_folding` -> `EGraphCanonicalizer.apply_algebraic_saturation`.
   - `ShapeCanonicalizer`: `apply_cast_initializer_folding` -> `apply_tflite_shape_cast_elimination` -> `apply_redundant_cast_elimination`.
   - `NormCanonicalizer.apply_conv_bn_folding` (when `fold_conv_bn=True`).
   - `ActivationCanonicalizer`: `Softmax`, `ERF GELU`, `Tanh GELU`, `SiLU`, `HardSwish`, `Relu6`, `Mish`.
   - `NormCanonicalizer`: `GroupNorm`, `LayerNorm`, `RMSNorm`.
   - `run_declarative_json_rules(..., phase="canonicalization")`.
   - `AxialSynthesizer.apply_index_tensor_routing` -> `ShapeCanonicalizer` (`Identity`, `Reshape`, `Squeeze/Unsqueeze`, `Pad-Conv`, `Transpose`, `apply_algebraic_structure_cleanup`).
4. **Stage 2 (Macro-Block Synthesis & Cleansing)**:
   - `AttentionSynthesizer`: `RoPE` -> `StaticFolder.apply_identity_scatter_nd_folding` -> `Gemma2 SoftCap` -> `DeepSeek MLA` -> `GatedUnit` -> `SoftmaxMatMul` -> `SDPA`.
   - `MathCanonicalizer.apply_linear_fusion` -> `FeedForwardSynthesizer` (`FeedForward`, `FeedForwardSwiGLU`).
   - `AttentionSynthesizer.apply_merge_heads_fusion` -> `AxialSynthesizer` (`AxialRearrange`, `Unbind`) -> `SplitQKV` -> `GatedAttention`.
   - `MacroBlockSynthesizer.run` (which internally runs `DynamicQuantLinear`, `phase="synthesis"` JSON rules, Transformer/Vision/Audio/General macros, and is followed by `phase="post_macro"` JSON rules).
   - `NormCanonicalizer.apply_skip_norm_fusion`.
   - **Per-Iteration Cleansing**: `ShapeCanonicalizer.optimize_function_bodies` -> `apply_common_subexpression_elimination` -> `MathCanonicalizer.apply_continuous_math_collapse` -> `apply_dead_code_elimination`.
5. **Convergence Exit**: Breaks early when post-iteration signature equals pre-iteration signature (capped at `max_iters`).
6. **Stage 3 (`OnnxExporter.export` / `PyTorchExporter`)**: Finalizes, lowers optional target, infers final shapes, checks model, and optionally saves or synthesizes standalone 3-file PyTorch code (`pytorch_codegen.py`).

- **Targeted Re-Simplification (`NeuronCompiler.micro_resimplify`)**: Re-runs bounded fixed-point optimization (`max_fixed_point_iters=2`) plus optional `custom_rules` on subgraphs discovered mid-reconstruction (also exposed via `NeuronGraph.resimplify()`).

---

## 3. Safe Subgraph Surgery, Parametric Lifting & Caching (`compiler/rewriter.py`)

- **`build_graph_maps(graph)`**: Builds `node_by_output`, `consumer_map`, `init_arrays` (initializers + `Constant` nodes, skipping `EXTERNAL` payloads), and `graph_outputs`.
- **`extract_closed_subgraph(...)`**: Bounded backward BFS (`max_nodes=256`) halting at `stop_tensors`; sets `is_closed=False` if any non-exit intermediate tensor feeds `graph_outputs` or external consumers.
- **`replace_nodes_topologically(...)`**: Drops nodes strictly by `id(node)`, inserts replacements at first dropped position, runs `toposort_graph` + `ensure_model_latest_opset`.
- **`canonicalize_subgraph_nodes(...)`**: Topologically sorts captured nodes, renames formal I/O (`in_*`, `out_*`) and internals (`t_*`), and inserts `Identity` if an external output aliases an external input.
- **`_parameterize_subgraph_for_function(canon_nodes)`**: Lifts attributes in `_PARAMETRIC_OP_ATTRS` (`Conv`, `ConvTranspose`, `Cast`, `Transpose`, `Softmax`, `ReduceMean`, `ReduceSum`) onto ONNX `AttributeProto.ref_attr_name` parameters (`n{idx}_{attr}`) and returns `(param_nodes, call_attrs)` so structurally identical blocks with distinct hyperparameters share one `FunctionProto`.
- **`GraphAnalysisContext`**:
  - `_compute_signature(model)` hashes `(len(nodes), len(initializers), tuple((n.op_type, tuple(n.input), tuple(n.output)) for n in nodes))` so in-place edge rewires always invalidate stale caches.
  - `ensure_fresh()` strips `"custom.pytorch"` functions on a temporary copy before running `onnx.shape_inference.infer_shapes` (skipped when `ByteSize() >= 1.8GB` or external tensors exist), then runs `SymbolicShapeEngine(model, init_arrays, base_shapes).propagate()` to backfill `tensor_shapes` and `sym_values`.

---

## 4. Commutative Fingerprinting & `OnnxExporter`

### `compiler/architectures/fingerprint.py`
- **`canonical_toposort_nodes(nodes)`**: Deterministic Kahn's sort breaking ties with `_node_attr_sort_key` via a min-heap so commutative/parallel subgraphs serialize consistently across exporters.
- **`compute_subgraph_fingerprint(...)`**: Sorts 2-input operands of `_COMMUTATIVE_OPS` (`Add`, `Mul`, `And`, `Or`, `Xor`, `Equal`, `Min`, `Max`, `Bitwise*`), normalizes internal tensor names (`_in*`, `_out*`, `_t*`), hashes constant payloads and attributes (rounding floats to 6 decimals), and returns an 8-char SHA-256 hex digest.
- **`ensure_specialized_function_proto(...)`**: Strictly emits to `FUNCTION_DOMAIN` (`"neuron.functions"`), registers optional `attributes` (for `ref_attr_name` parameterized functions), reuses matching defs, or monomorphizes `{fname}_{fp}` cleanly.

### `OnnxExporter` (`compiler/exporters/onnx_exporter.py`)
- **Quantized Lowering (`_lower_ort_quantized`)**: Recursively traverses both `model.graph.node` and `model.functions` (resolving formal-to-actual weight bindings across nested `QuantizedLinear` -> `DynamicQuantLinear` definitions, omitting zero-bias `neuron_dql_zero_bias`) to lower 2D `INT8`/`UINT8` projections into `com.microsoft::DynamicQuantizeMatMul` when `target="ort_quantized"` or `target="standard"` (unless `lower_ort_quantized=False`).
- Strips `"custom.pytorch"` functions when `emit_primitive_functions=False`, runs `prune_unused_functions`, `toposort_graph`, `ensure_model_latest_opset`, aligns `FunctionProto.opset_import`, runs final `onnx.shape_inference` + `SymbolicShapeEngine` `value_info` backfill (`infer_final_shapes=True`), sets metadata (`Engine`, `Applied_Rules`, `Engine_Mode`, `Total_Nodes`, `Total_Passes`), runs `onnx.checker.check_model`, and saves `>2GB` models cleanly via `save_as_external_data=True` (`{stem}.onnx.data`).
