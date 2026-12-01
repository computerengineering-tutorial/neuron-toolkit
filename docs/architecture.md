# System Architecture & Technical Design

`neuron-toolkit` is built as an extensible, decoupled multi-layer compiler and graph transformation platform. It bridges neural computational graph formats (ONNX, TFLite, Safetensors, and custom IR), providing tools for pattern recognition, optimization, hardware profiling, native execution, and numerical verification.

---

## High-Level Architecture Diagram

```mermaid
flowchart TD
    subgraph Layer1["Layer 1: Frontend Adapters & Memory Management"]
        P_ONNX["ONNXParser\n(LazyTensorMap, External Data Fallback)"]
        P_TFL["TFLiteParser\n(FlatBuffer Schema, Quantization, Signatures)"]
        P_JSON["Netron JSON Loader\n(Statistical Weights & Random Seed Ingestion)"]
    end

    subgraph Layer2["Layer 2: Unified Intermediate Representation (IR)"]
        IR["IRGraph\n(Framework-Agnostic Computational DAG)"]
        IR_N["IRNode (op_type, inputs, outputs, attributes, domain)"]
        IR_T["IRTensor (name, shape, dtype, data, quant_params)"]
        IR --- IR_N
        IR --- IR_T
    end

    subgraph Layer3["Layer 3: Query & Pattern Matching Engine"]
        Q["NeuronQuery\n(BFS/DFS, Set Operations, Backend Graph Memoization)"]
        P["Pattern Engine\n(Pattern DSL, Commutative Permutations, Root-Op Indexing)"]
    end

    subgraph Layer4["Layer 4: Transformation Passes & Equality Saturation"]
        PM["PassManager\n(run & run_until_fixed_point)"]
        RW["NeuronRewriter\n(Transactional AST Surgery & Kahn's Topological Sorter)"]
        EG["Equality Saturation\n(EGraph, Congruence Closure, Cost-Model DP Extractor)"]
        TP["Transformer Standard Passes\n(RMSNorm, SwiGLU, SDPA, RoPE)"]
        PM --- RW
        PM --- TP
        EG --- RW
    end

    subgraph Layer5["Layer 5: 3-Stage Universal Compiler Pipeline"]
        NC["NeuronCompiler (compile / micro_resimplify) & OptimizationPipeline"]
        S1["Stage 1: Micro-Canonicalization\n(SymbolicShapeEngine, StaticFolder, EGraph, Activation, Math, Norm, Shape)"]
        S2["Stage 2: Macro-Block Synthesis\n(SubgraphRewriter, Attention, FeedForward, MacroBlock + Mixins, Axial)"]
        S3["Stage 3: Target Exporters\n(OnnxExporter standard/ort_quantized & PyTorchExporter / 3-File Codegen)"]
        NC --> S1 --> S2 --> S3
    end

    subgraph Layer6["Layer 6: Architecture Signatures & Subgraph Fingerprinting"]
        AC["ArchitectureCatalog & SignatureEngine\n(Topological DAG Matching under neuron.functions)"]
        FP["Polymorphic & Parametric Fingerprinter\n(SHA-256 Monomorphization & ref_attr_name Lifting)"]
        AC --- FP
    end

    subgraph Layer7["Layer 7: Declarative JSON Rules Engine"]
        JRE["JSONRuleEngine\n(Phased Pipeline Dispatch & Generic Declarative Executor)"]
        JRS["JSONRule Schema\n(NodePattern + optional, RuleCondition, RuleAction + computed_attributes)"]
        JRD["Built-in Rules Catalog\n(63 Declarative Rewrite Descriptors)"]
        JRE --- JRS
        JRE --- JRD
    end

    subgraph Layer8["Layer 8: Hybrid ONNX + PyTorch Runtime & Cross-Verification"]
        PR["HybridRunner / PyTorchRunner\n(ORT Stages + PyTorch custom.pytorch + neuron.functions Inlining)"]
        REG["OpRegistry\n(Strictly Atomic custom.pytorch Kernels)"]
        CV["CrossVerifier\n(Multi-Trial ORT Reference vs HybridRunner + Expanded Node Telemetry)"]
        PR --- REG
        CV --- PR
    end

    subgraph Layer9["Layer 9: Profiling, Function Inspection, Viz, PyTorch Recon & Audit"]
        PROF["Hardware Profiler\n(FLOPs/MACs, Memory Lifetimes, Roofline Latency)"]
        SAFE["Zero-Dependency Safetensors\n(Serialization & In-Place Weight Replacement)"]
        VIZ["Visualizers, Diff & Lite-ML\n(Progressive Mermaid, Git-Style Graph Diff, WL-2 Similarity, HTML)"]
        RECON["Functions, Eval & Audit\n(NeuronFunction, @test_from_onnx, pytorch_blocks, bisector, auditor)"]
    end

    Layer1 --> Layer2
    Layer2 --> Layer3
    Layer3 --> Layer4
    Layer4 --> Layer5
    Layer5 --> Layer6
    Layer5 --> Layer7
    Layer5 --> Layer8
    Layer2 --> Layer9
    Layer8 --> Layer9
```

---

## Subsystem Details & Technical Deep Dive

### 1. Ingestion & Frontend Parsers (`neuron_toolkit.backends`)

`neuron-toolkit` decouples analysis and optimization algorithms from underlying file formats:

- **`ONNXParser`**: Parses `.onnx` models and populates `shape_info` via shape inference on a temporary copy (stripping `custom.pytorch` stubs so original `NodeProto` object identities and `model.graph.node` remain intact). Includes graceful fallback for detached external data buffers (`load_external_data=False`).
- **`LazyTensorMap`**: Memory-efficient dictionary mapping weight names to NumPy arrays with on-demand decoding plus non-materializing `tensor_shape()`, `tensor_dtype()`, `is_external_initializer()`, and `total_initializer_elements()` metadata for `>2GB` models.
- **`TFLiteParser` & `TFLiteRewriter`**: Deep FlatBuffer ingestion and serialization supporting quantization parameters, sparsity descriptors, metadata blocks, signature defs, and custom operator options.
- **`Netron JSON Loader`**: Reconstructs complete computational DAGs from Netron-compatible JSON files, with weight buffer generation using reproducible seeds or HuggingFace Safetensors.

---

### 2. High-Performance Query Engine (`neuron_toolkit.query`)

The `NeuronQuery` fluent builder provides SQL-like filtering and traversal over graph nodes:

- **Backend Memoization**: Caches topological dependency DAGs (`_cached_nx_graph`, `_cached_rx_graph`, `_cached_output_map`, `_cached_node_to_idx`) directly on the backend parser. Subsequent queries reuse graphs in $O(1)$ time without rebuilding.
- **Optimized Traversal**: Fast multi-source Breadth-First Search (BFS) using double-ended queues (`collections.deque`) with early termination and NetworkX `descendants()` / `ancestors()` delegation for unbounded traversals.
- **Set Operations**: First-class support for boolean set algebra (`q1 | q2`, `q1 & q2`, `q1 - q2`).

---

### 3. Pattern Matching Engine (`neuron_toolkit.pattern`)

- **Root-Op Indexing**: The `PatternDetector` indexes all graph nodes by opcode (`op_to_nodes`). Pattern searches immediately filter candidates down to matching root operators, eliminating expensive full-graph traversals.
- **Commutative Input Permutations**: Automatically tests permutations for commutative operations (`Add`, `Mul`, `Min`, `Max`, `Equal`, `LogicalAnd`, `LogicalOr`).
- **Declarative Constraints**: Match constraints on tensor shapes, ranks, numerical dtypes, and attribute dictionaries.

---

### 4. 3-Stage Universal Compiler Pipeline (`neuron_toolkit.compiler`)

The compiler layer introduces an enterprise-grade, sequential 3-stage optimization pipeline:

```
Stage 1: Micro-Canonicalization -> Stage 2: Macro-Block Synthesis -> Stage 3: Target Exporters
```

#### Stage 1: Micro-Canonicalization

Standardizes low-level operator expressions and eliminates redundancies:

- **`EGraphCanonicalizer`**: Runs bounded E-Graph equality saturation (`IdentityRule`, `DivReciprocalRule`, `DoubleUnaryRule`) in Stage 1 to collapse algebraic redundancies before pattern matching.
- **`ActivationCanonicalizer`**: Canonicalizes ERF GELU, Tanh GELU, SiLU, HardSwish, Mish, Relu6, and Softmax (`tol=1e-3`).
- **`MathCanonicalizer`**: Continuous constant arithmetic collapse, `Reciprocal`-to-`Div` folding, and `Linear` Gemm/MatMul fusion with arity consistency and shared weight deduplication.
- **`NormCanonicalizer`**: Opset-compatible LayerNorm, RMSNorm (preserving matched `Clip`/`Add` epsilon), GroupNorm (exact multi-group `FunctionProto`), and SkipNorm fusions.
- **`ShapeCanonicalizer`**: Folds `Cast` initializers, collapses reshapes, fuses 1D/2D/3D `Pad -> Conv` (including `Constant` pads and Opset 18+ `axes`), and performs CSE/DCE across nested `If`/`Loop` subgraphs.
- **`StaticFolder`**: Evaluates deterministic standard-ONNX constant subgraphs and identity `ScatterND` updates while guarding against non-deterministic RNG ops (`RandomUniform*`, `RandomNormal*`, `Bernoulli`, `Multinomial`, `Dropout`, `Unique`).

#### Stage 2: Macro-Block Synthesis & Safe Rewriting

Synthesizes high-level neural building blocks strictly under `FUNCTION_DOMAIN = "neuron.functions"` using `SubgraphRewriter` (`id(node)` tracking and bounded closed-subgraph extraction):

- **`AttentionSynthesizer`**: Fuses `ScaledDotProductAttention`, `SplitQKV`, `MergeHeads` (2D/3D rank-aware), `RotaryEmbedding`, and `GatedAttention`.
- **`FeedForwardSynthesizer`**: Fuses monolithic MLP and SwiGLU FFN blocks with content-hashed `"neuron.functions"` `FunctionProto`s.
- **`MacroBlockSynthesizer`**: Fuses `SpatialGatingUnit`, `HighwayBlock`, `SqueezeExcitation`, `DeepMLP_Norm_Act`, `MultiHeadAttention`, `GroupedQueryAttention`, `TransformerBlock`, `MoEBlock`, `MambaSSM`, `ShiftedWindowAttention`, `ViTPatchEmbedding`, and `MultiHeadLatentAttention` as expandable `"neuron.functions"` modules.
- **`AxialSynthesizer`**: Fuses Conformer `AxialRearrange`, `Unbind`, and `TensorRoute` (with `keepdims` parity and polymorphic monomorphization).

#### Stage 3: Target Exporters

- **`OnnxExporter`**: Finalizes two-tier domain separation (`"custom.pytorch"` atomic kernels vs `"neuron.functions"` composite `FunctionProto`s), supports `target="ort_quantized"` (`DynamicQuantizeMatMul` lowering), runs `prune_unused_functions`, topologically sorts nodes, backfills `SymbolicShapeEngine` shapes, aligns `ir_version`, supports `options={"emit_primitive_functions": False}`, and writes `>2GB` models via `save_as_external_data`.
- **`PyTorchExporter` & `pytorch_codegen.py`**: Lowers optimized graphs directly into executable `HybridRunner` (`PyTorchRunner`) instances or synthesizes deterministic 3-file standalone PyTorch projects (`<model>.py`, `<model>_onnx_loader.py`, `test_<model>_parity.py`) via `export_source()` / `generate_decoupled_pytorch_project()`.

---

### 8. Function Inspection, Visualization, Eval & Zero-Trust Audit (`functions`, `viz`, `eval`)

- **`neuron_toolkit.functions`**: `NeuronFunction` and `FunctionCallSite` resolve call-site bindings, `ref_attr_name` attributes, nested calls, weight extractors (`LinearWeights`, `ConvWeights`, `BatchNormWeights`, `GroupNormWeights`, `LayerNormWeights`, `QuantizedLinearWeights`, `StaticQuantizedWeights`), `detect_kv_cache_pairs`, and `extract_control_flow_subgraphs`.
- **`neuron_toolkit.viz`**: Progressive Mermaid diagrams (`to_mermaid`, `function_to_mermaid`, `node_window_to_mermaid`, `inspect_functions_summary`), git-style structural diffs (`diff_functions`, `diff_graphs`), and Lite-ML WL-2 TF-IDF similarity clustering (`compute_function_similarity`, `find_similar_top_level_nodes`).
- **`neuron_toolkit.eval`**: `infer_model_input_specs`, `@test_from_onnx` & `OnnxVerificationSuite`, 32 reusable `pytorch_blocks` (+ `export_standalone_blocks`), quantized `pytorch_helpers`, `bisect_onnx_divergence` / `bisect_with_hooks`, and Zero-Trust `auditor` (`audit_ast_purity`, `audit_cold_start_load`, `classify_onnx_tier`, `run_independent_audit`).

---

### 5. Semantic Architecture Signatures & Fingerprinting

- **Polymorphic Subgraph Fingerprinting (`compute_subgraph_fingerprint`)**: Computes deterministic 8-character SHA-256 content hashes of subgraphs to enable **polymorphic function monomorphization** (`FeedForward_swiglu_a1b2c3d4`) under `FUNCTION_DOMAIN = "neuron.functions"`. Automatically disambiguates colliding `(domain, fname)` signatures in `ensure_specialized_function_proto` while rejecting `"custom.pytorch"` or built-in domains for architecture modules.
- **`ArchitectureCatalog` & `SignatureEngine`**: Loads JSON block signatures from `block_signatures.json` and detects connected topological DAG motifs across ONNX graphs.

---

### 6. Declarative JSON Rules Engine (`neuron_toolkit.rules`)

- **`JSONRuleEngine`**: Dispatches built-in rule IDs through `OptimizationPipeline` and compiles/executes user-authored custom `JSONRule` files directly via `PatternDetector` + `SubgraphRewriter` (`execute_declarative_rule`), emitting Netron-expandable `"neuron.functions"` blocks.
- **Declarative Schema**: Encapsulates `NodePattern`, topological predicates (`RuleCondition`), and rewriting targets (`RuleAction`).
- **`export_simplified_onnx`**: Prunes unused `FunctionProto`s, topologically sorts nodes, registers used domains, and validates before saving.

---

### 7. Hybrid ONNX + PyTorch Runtime & Cross-Verification (`neuron_toolkit.runtime`)

- **`HybridRunner` (`PyTorchRunner` alias)**: Partitions graphs into contiguous execution stages by backend affinity:
  - Standard ONNX nodes and pure-ONNX `FunctionProto`s execute on **ONNX Runtime** (`ort.InferenceSession`), keyed per stage by `(dtype_sig, rank_sig)` for dynamic shapes/ranks.
  - Strictly atomic `custom.pytorch` kernels execute on **PyTorch** via `OpRegistry`.
  - Hybrid `"neuron.functions"` `FunctionProto`s (whose bodies invoke `custom.pytorch` ops) are iteratively expanded in an internal execution copy while preserving the user's `ModelProto`.
- **`OpRegistry`**: Registers atomic PyTorch kernels exclusively under `"custom.pytorch"` (no built-in standard ONNX ops), including an AST-based safe math evaluator (`_safe_eval_math`).
- **`CrossVerifier`**: Differential testing harness comparing the reference model on ONNX Runtime against the compiled model on `HybridRunner` (`MAE`, `Max Abs Diff`, `MSE`, and `Cosine Similarity`).
