# 06. Core `NeuronGraph`, Backends, IR, Query, Pattern, Passes, Profiler, `viz/` & CLI

> **Navigation**: [INDEX](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/INDEX.md) | [01. Pipeline](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/01_pipeline_and_rewriter.md) | [04. Runtime](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/04_rules_runtime_verification.md) | [05. PyTorch Recon](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/05_pytorch_reconstruction_and_eval.md)

---

## 1. Unified Facade (`src/neuron_toolkit/graph.py`) & Interchange (`exporter.py`)

- **`NeuronGraph`**: Accepts `.onnx`, `.tflite`, `.bin`, `.json`, raw `bytes`, `dict`, `onnx.ModelProto`, or `tflite.Model`.
  - Exposes `query()`, `match()`, `findall()`, `replace()`, `rewriter()`, `to_ir()`, `optimize()`, `equality_saturation()`, `profile()`, `apply_rules()`, `apply_json_rules()`, `compile()`, `resimplify()`, `slice()`, `slice_node()`, `cross_verify(..., trials=..., seed=...)`, `compare_outputs()`, `verify_against_pytorch()`.
  - Exposes `FunctionProto` & visualization methods: `functions`, `function(name)`, `call_sites()`, `extract_{embeddings,norms,linears,convs,batchnorms,groupnorms}()`, `to_mermaid(...)`, `inspect_functions()`, `function_to_mermaid(...)`, `similar_functions()`, `diff_functions()`, `to_html()`.
- **`exporter.py`**: Netron-compatible `export_graph_dict` / `export_graph_json` (weight statistics without raw tensors), `load_graph_from_json`, `build_onnx_model_from_json`, `build_tflite_model_from_json`, and zero-dependency `export_safetensors` / `load_safetensors`.

---

## 2. Backends (`src/neuron_toolkit/backends/`)

- **ONNX (`backends/onnx/{parser,rewriter,utils}.py`)**:
  - `ONNXParser`: Populates `shape_info` on a temporary stripped copy so `NodeProto` identities are preserved; handles detached external data cleanly.
  - `LazyTensorMap`: Defers NumPy materialization for ONNX initializers and provides non-materializing metadata (`tensor_shape`, `tensor_dtype`, `is_external_initializer`, `total_initializer_elements`, `get_readonly`) so `>2GB` models never OOM during inspection.
- **TFLite (`backends/tflite/{parser,rewriter,options,utils}.py`)**: FlatBuffer parser/rewriter preserving quantization parameters, sparsity, metadata, and signature defs.

---

## 3. Unified IR, Query, Pattern, Passes & Profiler

- **`ir/` (`core.py`, `adapters.py`)**: `IRGraph` ($O(1)$ `producers`/`consumers` maps), `IRNode`, `IRTensor`, `ONNXAdapter`, `TFLiteAdapter`.
- **`query/core.py` (`NeuronQuery`)**: SQL-like fluent filtering (`op`, `name`, `rank`, `dtype`, `attr`, `has_params`, `find_by_tensor`), BFS/ancestor/descendant traversals with cached backend DAGs (`_cached_nx_graph`), and set algebra (`|`, `&`, `-`).
- **`pattern/` (`dsl.py`, `_activations.py`, `_matcher.py`, `detector.py`, `models.py`, `rules.py`)**: Operator-overloaded `Pattern` DSL (`+`, `*`, `/`, `@`, `.capture()`, `.where()`, `.with_domain()`, `.no_external_consumers()`, `.optional_inputs()`, `.commutative()`), root-op-indexed `PatternDetector`, and `RewriteRule`.
- **`passes/` (`base.py`, `manager.py`, `standard.py`, `transformer.py`)**: `PassManager` (`run`, `run_until_fixed_point`), standard passes (`FuseConvBN`, `DeadCodeElimination`, `ConstantFolding`, `CommonSubexpressionElimination`, `FuseGELU`, `FuseLayerNorm`, `FuseConvActivation`), and transformer passes (`FuseRMSNorm`, `FuseSwiGLU`, `FuseAttention`, `FuseRotaryEmbedding`).
- **`profiler/` (`flops.py`, `memory.py`, `roofline.py`, `report.py`)**: Analytical `FLOPsProfiler`, tensor-lifetime `MemoryTimelineSimulator` (naive vs peak working set + buffer reuse), and `RooflineAnalysis` across `NVIDIA_A100_SXM4_80GB`, `NVIDIA_H100_SXM5`, `NVIDIA_RTX_4090`, `APPLE_M3_MAX`, `ARM_CORTEX_A78`, and `GENERIC_CPU`.

---

## 4. Visualization, Structural Diff & Lite-ML Similarity (`src/neuron_toolkit/viz/`)

- **`viz/mermaid.py`**:
  - `to_mermaid(..., include_attrs=True, include_shapes=False, include_edge_labels=False, collapse_constants=False, mark_functions=True)`: Renders Mermaid flowcharts with `format_onnx_attributes` and function call markers.
  - `inspect_functions_summary`: Structured inventory of every `FunctionProto` (`inner_nodes`, `expanded_nodes`, `call_count`, `nested_functions`).
  - `function_to_mermaid` & `node_window_to_mermaid`: Progressive Mermaid views of a single `FunctionProto` or a `k`-hop tensor/node neighborhood.
- **`viz/diff.py`**: Canonicalizes nodes and computes git-style unified structural diffs + similarity scores via `diff_functions` and `diff_graphs` (`GraphDiffResult`).
- **`viz/similarity.py`**: Lite-ML structural clustering over Weisfeiler-Lehman (`wl_depth=2`) neighborhood tokens + TF-IDF cosine + op sequence similarity (`extract_wl_tokens`, `compute_function_similarity`, `find_similar_top_level_nodes`, `SimilarityCluster`, `SimilarityPair`).
- **`viz/__init__.py`**: Also exposes `to_html()` standalone Mermaid.js viewer.

---

## 5. Developer CLI (`src/neuron_toolkit/cli.py`) & Tools (`tools/`)

- **`neuron` CLI subcommands**:
  - `inspect`: Summary, input/output tensors, and op breakdown.
  - `profile`: FLOPs, memory timeline, and Roofline latency (`--device`, `--dtype`, `--format [text|json|markdown]`).
  - `optimize`: Run `PassManager` passes from CLI (`--passes`, `--output`).
  - `diff`: Compare two models (`--git` emits git-style structural unified diff via `viz.diff_graphs`).
  - `analyze`: Inspect custom `FunctionProto` inventory, Lite-ML similarity clusters (`--threshold`), single function Mermaid (`--func`), or diff two functions (`--diff-funcs A B`).
  - `export`: Export to `json`, `html`, `mermaid`, or `safetensors`.
  - `ast`: AST codemap/symbol query/missing-docstrings scanner delegating to `.task_helper/ast_graph.py`.
- **`tools/` utilities**: `simplify_dir.py`, `validate_rules.py`, `list_onnx_ops.py` (Core ONNX + `com.microsoft` op schema inspector), `eval_agent_harness.py`, `analyze_generators_ast.py`.
