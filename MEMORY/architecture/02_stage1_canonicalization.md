# 02. Stage 1: Micro-Canonicalization & Symbolic Shapes

> **Navigation**: [INDEX](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/INDEX.md) | [01. Pipeline](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/01_pipeline_and_rewriter.md) | [03. Stage 2](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/03_stage2_synthesis.md) | [04. Runtime](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/04_rules_runtime_verification.md)

Stage 1 (`src/neuron_toolkit/compiler/passes/canonicalization/`, `src/neuron_toolkit/compiler/symbolic_shape.py`, `src/neuron_toolkit/egraph/`) transforms raw PyTorch/TF/TFLite-converted ONNX graphs into canonical primitives before Stage 2 macro synthesis.

---

## 1. `SymbolicShapeEngine` (`compiler/symbolic_shape.py`)
**Purpose**: Resolve unknown ONNX dimensions (`unk__*`, `None`) through dynamic shape plumbing without heavy constraint solvers.
- **Propagated State**:
  - `tensor_shapes`: maps tensor name -> list of `int | str | None` (`sym_{idx}_{ax}` seeded for unnamed dynamic input dims).
  - `sym_values`: maps 1D integer/shape tensor name -> symbolic dim expressions (`Shape -> Gather -> Concat -> Reshape`).
- **Dynamic `Slice` Guard (`_resolve_slice_shape`)**: Clears dynamically sliced axes to `None` rather than retaining static buffer dims (e.g., `8192` on RoPE `Cos`/`Sin` caches), preventing `Shape -> Constant` folding from freezing dynamic sequence lengths.
- **`FunctionProto` Body Propagation (`propagate_function_body`)**: Propagates call-site `input_shapes`, `input_sym_values`, and `ref_attr_name` attributes through `FunctionProto` bodies (used by `FunctionCallSite.shape_info`).
- **Consumers**: Invoked by `GraphAnalysisContext.ensure_fresh`, `ShapeCanonicalizer.apply_algebraic_structure_cleanup` / CSE, `OnnxExporter.export` (`value_info` backfill), and `functions.core.FunctionCallSite.shape_info`.

---

## 2. `StaticFolder` (`static_folder.py`)
**Purpose**: Fold compile-time constant generator sub-DAGs and redundant cache writes.
- **`apply_static_subgraph_folding`**: Evaluates standard-ONNX nodes whose inputs are initializers, `Constant`s, or already-static tensors via `onnx.reference.ReferenceEvaluator`, with a pure-NumPy `Range` fallback for edge cases. Skips external (`>2GB`) tensors and `NON_DETERMINISTIC_OPS` (`RandomUniform`, `RandomUniformLike`, `RandomNormal`, `RandomNormalLike`, `Bernoulli`, `Multinomial`, `Dropout`, `Unique`).
- **`apply_identity_scatter_nd_folding`**: Rewires static `ScatterND(data, indices, updates)` back to `data` when `updates == data[indices]`, enabling DCE to drop upstream generator chains.

---

## 3. `EGraphCanonicalizer` (`egraph_canonicalizer.py`) & `egraph/`
**Purpose**: Bounded equality saturation over standard algebraic ops (`Add`, `Sub`, `Mul`, `Div`, `Reciprocal`, `Neg`, `Identity`).
- **Saturation (`max_iterations=4`, `node_limit=8000`)**: Applies `IdentityRule`, `CommutativeRule`, `DoubleUnaryRule`, `DivReciprocalRule`, `ConstantFoldRule`, and `SiluFusionRule` with `NodeCountCostModel`.
- **Safety Guards**:
  - Scalar broadcast guard: only ingests scalar or `(1,)` constants as `Const` E-nodes.
  - Quantization precision guard: disables `DivReciprocalRule` when `DynamicQuantizeLinear` is present.
  - Self-loop guard: non-synthesized `Var` representatives select the topologically earliest producer; `graph_outputs` and dtypes/shapes are checked before aliasing.

---

## 4. `ShapeCanonicalizer` (`shape_canonicalizer.py`)
**Purpose**: Eliminate redundant casts, layout plumbing, algebraic boilerplate, duplicates, and dead/intra-function bloat across the main graph and nested `If`/`Loop` subgraphs.

- **Cast Optimization**:
  - `apply_cast_initializer_folding` (alias `apply_cast_conv_weight_folding`): Pre-casts static initializers using recursive `collect_consumed` traversal across `If`/`Loop`.
  - `apply_tflite_shape_cast_elimination`: Eliminates TFLite-converted `Cast(INT64 -> INT32)` -> shape/broadcast arithmetic (`Add`, `Sub`, `Mul`, `Div`, `Min`, `Max`, `Unsqueeze`, `Squeeze`, `Reshape`, `Slice`, `Concat`, `Gather`, `Equal`, `Greater`, `Less`) -> `Cast(INT32 -> INT64)` round-trip chains cleanly without altering tensor arithmetic semantics.
  - `apply_redundant_cast_elimination`: Removes identity casts and collapses `Cast(A -> B) -> Cast(B -> C)` into `Cast(A -> C)`.
- **Layout & Shape Plumbing**:
  - `apply_identity_elimination` (`Identity`, `Add(0)`, `Sub(0)`, `Mul(1)`, `Div(1)`), `apply_transpose_cancellation`, `apply_reshape_collapsing`, `apply_squeeze_unsqueeze_cancellation`, and `apply_pad_conv_fusion` (1D/2D/3D constant `0` pads).
  - **Algebraic & Structural Cleanups (`apply_algebraic_structure_cleanup`)**:
  - Nested `Concat` flattening on matching axis, zero-length `Slice(starts==ends)` omission in `Concat`, single-input `Concat -> Identity`, and dynamic `Reshape(x, Concat([1], Gather(Shape(x), ...))) -> Unsqueeze(x, [0])`.
  - Unwrapping 2D-flattened `Reshape -> LayerNormalization(axis=-1) | QuantizedLinear | DynamicQuantLinear | DynamicQuantizeMatMul | Linear | MatMul -> Reshape` pairs back to native N-D shapes.
  - Eval `Dropout(ratio=0 or training_mode=False) -> Identity` (when mask output is unused).
  - No-op `Pad(all zeros) -> Identity` and no-op `Slice(starts=0, steps=1, ends>=dim/INT64_MAX) -> Identity`.
  - Static boolean `Where` bypass, static `Gather(Concat/Shape)` resolution via `sym_values`, and concrete `Shape -> Constant` folding when all input dims are positive ints.
- **Graph & `FunctionProto` Cleansing**:
  - `apply_common_subexpression_elimination`: Deduplicates identical nodes (covering `Cos`, `Sin`, `Sqrt`, `Reciprocal`, `Reshape`, `Transpose`, `Expand`, `Equal`, `Not`) and aliases equivalent symbolic shape expressions (`sym_values`), preserving `Constant`s exposed in `graph.output`.
  - `optimize_function_bodies`: Runs `BiasGelu` (`apply_bias_gelu_fusion`), multi-consumer `SkipNorm`, TFLite cast elimination (incl. `Div` shape chains), cast/identity/reshape/squeeze/pad-conv/transpose/algebraic/CSE/DCE cleanup inside each `FunctionProto` (skipping `ref_attr_name` rewrite-sensitive ops), syncs `com.microsoft` opsets, converts generated initializers back to inline `Constant`s, re-sorts with `canonical_toposort_nodes`, and iteratively deduplicates identical `"neuron.functions"` definitions across nested callers via `compute_subgraph_fingerprint`.
  - `apply_dead_code_elimination` & `prune_unused_functions`.

---

## 5. `ActivationCanonicalizer`, `NormCanonicalizer` & `MathCanonicalizer`

- **`ActivationCanonicalizer` (`activation_canonicalizer.py`)**:
  - **Core ONNX**: `Gelu(approximate='none' | 'tanh')`, `HardSwish`, `Mish`, `Softmax`, `Clip(0, 6)` (`modern_onnx`).
  - **Microsoft ORT**: `com.microsoft::ScaledSiLU`, `com.microsoft::BiasGelu` (`Add(x, bias_1d) -> Gelu(approximate='none')`).
  - **Pure-ONNX `neuron.functions`**: `Relu6` (built via `onnx.helper` + `ensure_specialized_function_proto` in `function_proto` mode, zero PyTorch export).
- **`NormCanonicalizer` (`norm_canonicalizer.py`)**:
  - **`apply_conv_bn_folding`**: Fuses inference `Conv + BatchNormalization` (`training_mode == 0`) directly into folded `Conv` weight and bias when `fold_conv_bn=True`. Leaves pre-activation `BN -> Conv` blocks untouched for `ResidualBlock` synthesis.
  - **Norm Fusions**: Core ONNX `GroupNormalization`, `RMSNormalization`, `LayerNormalization`, and multi-consumer `com.microsoft::{SkipLayerNormalization, SkipSimplifiedLayerNormalization}` (using optional `out[3]` skip-add sum when residual `Add` has additional consumers).
- **`MathCanonicalizer` (`math_canonicalizer.py`)**:
  - **`apply_linear_fusion`**: Fuses `MatMul + Add`, `Gemm`, and 2D `MatMul` into pure-ONNX `neuron.functions::Linear` (via `onnx.helper` + `ensure_specialized_function_proto`, optional bias normalization, shared weight deduplication).
  - **`apply_reciprocal_mul_fold`** & **`apply_continuous_math_collapse`**.
