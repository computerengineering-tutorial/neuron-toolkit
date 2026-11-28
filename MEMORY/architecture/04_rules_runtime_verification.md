# 04. JSON Rules, Hybrid Runtime & Cross-Verification Strategy

> **Navigation**: [INDEX](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/INDEX.md) | [01. Pipeline](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/01_pipeline_and_rewriter.md) | [02. Stage 1](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/02_stage1_canonicalization.md) | [03. Stage 2](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/03_stage2_synthesis.md)

---

## 1. Declarative JSON Rules Engine (`src/neuron_toolkit/rules/`) & Validator (`tools/validate_rules.py`)

### Rule Schema & Capabilities (`schema.py`, `engine.py`)
Built-in rules live in `src/neuron_toolkit/rules/definitions/*.json` (62 rule definitions).
- **`NodePattern`** (`schema.py`):
  - Supports pipe-delimited alt ops (`"Div|Mul"`), suffix wildcards (`"Conv*"`), `"*"`, attributes, **`optional: bool`**, and **`passthrough_input: str`** (when an optional node like a shape `Cast` is absent in the graph, its output variable cleanly aliases `passthrough_input`).
- **`RuleCondition`**:
  - Evaluates tensor/attribute predicates (`is_initializer`, `scalar_approx`, `first_elem_eq`, `init_len_eq`, `array_eq`, `attr_eq`, `not_has_attr`, etc.).
- **`RuleAction`**:
  - Supports `replace_op`, `fuse_to_function` (emitting expandable `"neuron.functions"` `FunctionProto`s with SHA-256 fingerprinting via `monomorphize`), `replace`, `optional_inputs`, **`target_nodes`** (multi-node replacement templates), and **`computed_attributes`** (evaluating arithmetic/array expressions on bound attributes/initializers at match time).
- **`JSONRule`**:
  - Supports **`executable: bool`**, **`phase`** (`"canonicalization"`, `"synthesis"`, or `"post_macro"`), **`priority`**, **`subgraph_span`**, **`fixed_point: bool`** (loops executable rule until no further matches), and **`mutually_exclusive_group: str`** (skips lower-priority rules in the same group once a higher-priority rule fires in that phase).
  - **`clear_executable_rules_cache()`**: Clears cached loaded executable rules for live rule reloads in tests or interactive authoring.

### Rule Discovery & Formal Validation (`tools/validate_rules.py`)
- Validates schema structure, duplicate `NodePattern.id`, condition references (`tensor`, `node`), `copy_attributes_from`, and `action.outputs` bindings (`$var` / `$var?`) across every `rules/definitions/*.json` file.
- `--strict` mode escalates warnings to errors and automatically synthesizes minimal ONNX test graphs for pure-ONNX executable rules (`DequantizeLinear`, `QuantizeLinear`, `Conv`, `Add`, `GlobalAveragePool`, `Cast`, `Where`, `Identity`, `Mul`, `Sub`, `Relu`, `Sigmoid`, `Clip`) to verify real pattern match + node reduction.
- Supports `--json` machine-readable output.

---

## 2. Hybrid ONNX + PyTorch Runtime (`src/neuron_toolkit/runtime/`)

### `OpRegistry` (`registry.py`) & `HybridRunner` (`runner.py`)
- **`HybridRunner`** (`PyTorchRunner` alias) guarantees executability even when models mix standard ONNX ops, ORT contrib ops, `"neuron.functions"`, and `"custom.pytorch"` fallback kernels.
- **Selective Function Inlining (`_expand_functions_in_exec_model`)**:
  - Standard-only `"neuron.functions"` `FunctionProto`s run directly in ONNX Runtime.
  - Any `FunctionProto` containing `"custom.pytorch"` calls inside its body (`_function_needs_inlining`) is iteratively inlined on an internal execution copy without mutating the exported `ModelProto`.
- **Topological Stage Partitioning & Dynamic Caching**:
  - Partitions `"ort"` vs `"pytorch"` contiguous stages via Kahn's topological sort (`toposort_graph`, handling outer inputs of `If`/`Loop` subgraphs) and caches ORT `InferenceSession`s keyed by `(dtype_sig, rank_sig)`.

---

## 3. Differential Cross-Verification (`cross_verifier.py` & `tools/simplify_dir.py`)

### `CrossVerifier` Strategy
- **Input Bound & Mask Inference (`_infer_input_bounds`)**:
  - Traces `Gather(data, indices)` index inputs back to graph inputs (through `Identity`/`Cast`/`Reshape`/`Squeeze`/`Unsqueeze`) to cap generated `INT32`/`INT64` index values strictly within `data.shape[axis]`.
  - Traces `Where(cond, ...)` and mask-named float inputs to generate binary `{0.0, 1.0}` masks cleanly.
- **Multi-Trial & External-Data Verification**:
  - `verify(inputs=..., trials=N, seed=S)` (also forwarded through `NeuronGraph.cross_verify(..., trials=N, seed=S)`) runs `N` reproducible seeds and aggregates worst-case `max_abs_diff`, `mse`, and minimum `cosine_similarity`.
  - Automatically falls back to temporary `save_as_external_data` when verifying models with `ByteSize() >= 1.8GB` on ORT.
  - Relaxes `atol`/`rtol`/`min_cosine_similarity` appropriately when `DynamicQuantizeLinear`/`QuantizeLinear` quantization ops exist in the reference graph.
- **Expanded Node & Function Block Telemetry (`CrossVerificationReport`)**:
  - Tracks `original_nodes`, `simplified_nodes`, `standard_nodes`, `function_nodes`, `function_defs`, `function_inner_nodes_sum` (sum of inner nodes across unique `"neuron.functions"` defs), `expanded_nodes` (`Actual Nodes (Exp.)` recursively expanding all function calls), `custom_nodes`, `standard_op_breakdown`, `custom_op_breakdown`, and `function_def_details` (`(fname, calls, inner_cnt)`).

### Batch Verification CLI (`tools/simplify_dir.py`)
- Recursively finds `*.onnx` (skipping `*_simplified.onnx`), runs `NeuronCompiler.compile(graph, options={"target": args.target})`, saves `*_simplified.onnx`, measures `compile_ms` + `orig_mb`/`opt_mb`, and runs `graph.cross_verify(compiled, trials=args.trials, seed=args.seed)`.
- Flags: `--json`, `--trials`, `--seed`, `--target [standard|ort_quantized]`.
