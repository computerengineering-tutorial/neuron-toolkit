# 05. PyTorch Reconstruction, `functions/`, `eval/` & Agentic Harness

> **Navigation**: [INDEX](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/INDEX.md) | [01. Pipeline](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/01_pipeline_and_rewriter.md) | [04. Runtime](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/04_rules_runtime_verification.md) | [06. Core/Viz/CLI](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/06_core_graph_ir_viz_profiler_cli.md)

This layer turns compiled/simplified ONNX graphs into **standalone, audited pure-PyTorch modules** using semantic weight extraction, 32 reusable building blocks, deterministic 3-file codegen, decorator-driven ORT parity testing, binary-search divergence bisection, and zero-trust AST/runtime auditing.

---

## 1. FunctionProto Query & Weight Extraction (`src/neuron_toolkit/functions/core.py`)

Directly integrated on `NeuronGraph` via `.functions`, `.function(name)`, `.call_sites(...)`, `.extract_embeddings()`, `.extract_norms()`, `.extract_linears()`, `.extract_convs()`, `.extract_batchnorms()`, `.extract_groupnorms()`:

- **`NeuronFunction`**: Wraps a `FunctionProto` inside a parent `ModelProto`, exposing `.query()`, `.match()`, `.findall()`, `.nested_functions()`, `.call_sites()`, `.port_summary()`, `.to_graph()`, `.to_mermaid()`, and `.diff()`.
- **`FunctionCallSite`**: Binds a call `NodeProto` (top-level or nested via `bind_nested()`) to its parent `tensor_map` and `ref_attr_name` attributes (`_resolve_node_attrs()`), providing:
  - `.bindings` (`FunctionPortBinding`), `.bound_weights`, `.dynamic_ports`, `.resolve_tensor()`, `.shape_info` (via `SymbolicShapeEngine.propagate_function_body`), and `.query()`.
  - Semantic weight extractors returning typed dataclasses with `.to_module()` / `.into_module()`:
    - `extract_linears` (`LinearWeights`), `extract_layernorms` (`LayerNormWeights`), `extract_convs` (`ConvWeights`), `extract_batchnorms` (`BatchNormWeights`), `extract_groupnorms` (`GroupNormWeights`), `extract_rotary_embeddings` (`RotaryEmbeddingWeights`).
    - Quantized extractors: `extract_quantized_linears` (`QuantizedLinearWeights` for `DynamicQuantizeMatMul`), `extract_static_quantized_linears` / `extract_static_quantized_convs` (`StaticQuantizedWeights` for QDQ / `QLinear*`).
    - `extract_constants(...)` for bound parameter tensors & inline `Constant`s.
- **Top-Level Structural Helpers**:
  - `detect_kv_cache_pairs(model)` -> `KVCachePair` (autoregressive `past -> present` caches updated via `Concat` or `ScatterND`).
  - `extract_control_flow_subgraphs(model)` -> `ControlFlowSubgraphInfo` (`If`, `Loop`, `Scan` branch summaries).
  - `build_parent_tensor_map(model)`, `find_call_sites(...)`, and `extract_top_level_embeddings` / `extract_top_level_norms` / `extract_top_level_linears` / `extract_top_level_convs` / `extract_top_level_batchnorms` / `extract_top_level_groupnorms` / `extract_top_level_static_quantized_{linears,convs}`.

---

## 2. Deterministic 3-File PyTorch Codegen (`compiler/exporters/pytorch_codegen.py` & `pytorch_exporter.py`)

- **`PyTorchOpEmitterRegistry`**: Canonical Op-to-PyTorch emitter registry handling standard ONNX ops, `com.microsoft` ops (`SkipLayerNormalization`, `SkipSimplifiedLayerNormalization`, `DynamicQuantizeMatMul`, `ScaledSiLU`, `BiasGelu`), and `"neuron.functions"` macro blocks (`Linear`, `RMSNorm`, `FeedForward`, `FeedForwardSwiGLU`, `MultiHeadAttention`, `ResidualBlock`, `RotaryEmbedding`, `ScaledDotProductAttention`, etc.).
- **`synthesize_pytorch_code(model, ...)` / `generate_decoupled_pytorch_project(model, output_dir, ...)`** (and `PyTorchExporter.export_source(...)`):
  - Emits **3 decoupled files**:
    1. `<model>.py`: Pure PyTorch `nn.Module` + `ModelConfig` + `from_pretrained()` + `.to_float()` (zero `onnx`, `onnxruntime`, or `neuron_toolkit` imports).
    2. `<model>_onnx_loader.py`: Extracts ONNX weights into `.safetensors` + `<model>_config.json`.
    3. `test_<model>_parity.py`: `@test_from_onnx` parity verification harness.
  - `GeneratedProjectCode.auto_coverage_ratio` reports what fraction of graph nodes lowered deterministically without `TODO` stubs.

---

## 3. Evaluation, Blocks, Bisection & Zero-Trust Auditing (`src/neuron_toolkit/eval/`)

| Module | Responsibility | Key Symbols |
| :--- | :--- | :--- |
| `input_specs.py` | Safe input signature & range inference (Gather/OneHot/Scatter bounds, Where/attn masks, spatial minimums) | `InputTensorSpec`, `infer_model_input_specs`, `generate_numpy_inputs` |
| `onnx_test.py` | Subgraph cutting, ORT safe session opening (`strip_undefined_value_info`, `open_ort_session_safe`), weight matching, and `@test_from_onnx` decorator + multi-target `OnnxVerificationSuite` | `test_from_onnx`, `OnnxVerificationSuite`, `cut_onnx_subgraph`, `extract_onnx_weights`, `load_onnx_weights_into_module`, `OnnxTestSuiteReport` |
| `pytorch_blocks.py` | 32 canonical `nn.Module` blocks with `from_call_site()` + standalone source extraction (`export_standalone_blocks`) | `RMSNorm`, `SkipLayerNorm`, `SkipRMSNorm`, `Linear`, `GatedUnit`, `FeedForward`, `FeedForwardSwiGLU`, `SplitQKV`, `MergeHeads`, `AxialRearrange`, `RotaryEmbedding`, `AttentionKeyPaddingMask`, `MultiFieldEmbedding`, `ResidualBlock`, `LogitsSoftCap`, `SoftmaxMatMul`, `ScaledDotProductAttention`, `MultiHeadAttention`, `MultiHeadLatentAttention`, `DifferentialAttention`, `HighwayBlock`, `SqueezeExcitation`, `SpatialGatingUnit`, `ViTPatchEmbedding`, `ShiftedWindowAttention`, `MambaSSM`, `AudioLogMelCompressor`, `SequenceClassifierHead`, `MultiTaskDecoderHead`, `DeepMLPNormAct`, `export_standalone_blocks` |
| `pytorch_helpers.py` | Quantized modules (`DynamicQuantizedLinear`, `StaticQuantizedLinear`, `StaticQuantizedConv2d`, `QDQAct`), `.to_float()` conversion, and `.safetensors`/`.pt` export | `dequantize_onnx_tensor`, `convert_to_float_linears`, `convert_to_float_modules`, `export_pytorch_weights` |
| `bisector.py` | Topological binary search across intermediate ONNX edges vs PyTorch tensors/hooks to pinpoint first diverging layer | `bisect_onnx_divergence`, `bisect_with_hooks`, `BisectionReport`, `BisectProbeResult` |
| `auditor.py` | Zero-Trust AST purity check, cold-start `strict=True` reload, ONNX tier policy (`classify_onnx_tier`), multi-shape ORT fuzzing, `torch.export` check, and SHA-256 receipt generation | `run_independent_audit`, `audit_ast_purity`, `audit_cold_start_load`, `classify_onnx_tier`, `AuditTierPolicy`, `AstPurityResult` |
| `verifier.py` | Legacy/high-level subgraph differential verifier (`NeuronGraph.compare_outputs`, `@verify_against_pytorch`) | `GraphVerifier`, `_is_tflite_runnable` |

---

## 4. Agentic ONNX-to-PyTorch Harness (`.agents/plugins/onnx-to-pytorch/` & `tools/eval_agent_harness.py`)

- **`scripts/onnx_harness.py`**: Token-frugal progressive disclosure CLI (`overview`, `profile`, `quant-summary`, `probe-shapes`, `inspect-clusters`, `inspect-func`, `inspect-top`, `fn-bindings`, `scaffold --split`, `micro-resimplify`, `bisect`, `eval-edge`, `diff-onnx-vs-pt`).
- **`scripts/memory_store.py`**: Bottom-up dependency DAG & active note/failure/receipt persistence under `.neuron_memory/<slug>/` (`init-dag`, `next`, `status`, `query`, `note`, `save-block`). Enforces max 2 blind retries before bisection and requires a verified `audit_receipt.json` before `<top_level>` can be marked `verified`.
- **`scripts/audit_reconstruction.py` & `scripts/mcp_server.py`**: Standalone audit CLI and MCP server (`onnx-to-pytorch-harness`) exposing harness, memory, debugging, and audit tools to `onnx-reconstructor` and `onnx-auditor` agents.
- **`tools/eval_agent_harness.py`**: End-to-end benchmark runner evaluating harness telemetry, `pytorch_codegen` coverage, and `run_independent_audit` across synthetic model families.
