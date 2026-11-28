# ONNX Simplification Architecture Wiki

> **Maintenance & Agentic AI Hub**: Read this `INDEX.md` first to understand the system boundaries and jump directly to the relevant module page.

---

## System Interconnection Map

```mermaid
flowchart TD
    Entry["Entry Points\nNeuronCompiler.compile / JSONRuleEngine.apply / tools/simplify_dir.py"]
    Driver["OptimizationPipeline.run\n(Fixed-Point Convergence Loop)"]
    Ctx["CompilerContext & GraphAnalysisContext\n(Topology, SymbolicShapeEngine, Pass Filtering)"]
    S1["Stage 1: Micro-Canonicalization\nStaticFolder -> EGraph -> Shape/Cast -> ConvBN -> Act -> Norm -> JSON Rules"]
    S2["Stage 2: Macro-Block Synthesis & Cleansing\nAttention -> FeedForward -> Axial -> MacroBlock (+ Mixins + JSON Rules) -> FuncOpt -> CSE/DCE"]
    RW["SubgraphRewriter & Fingerprinter\n(id-based Surgery, Closed Subgraph BFS, SHA-256 & Parametric FunctionProto)"]
    S3["Stage 3: Exporters\nOnnxExporter (standard / ort_quantized, >2GB ext data) / PyTorchExporter"]
    RT["HybridRunner & OpRegistry\n(ORT Stages + Function Inlining + Optional custom.pytorch Fallback)"]
    CV["CrossVerifier & validate_rules\n(Multi-Trial ORT Parity, Expanded Node Telemetry, Strict Rule Validation)"]

    Entry --> Driver
    Driver <--> Ctx
    Driver --> S1 --> S2
    S1 <--> RW
    S2 <--> RW
    S2 --> S3
    S3 --> RT
    RT --> CV
```

---

## Wiki Pages

| Page | Focus | Source Modules |
| :--- | :--- | :--- |
| [01_pipeline_and_rewriter.md](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/01_pipeline_and_rewriter.md) | Pipeline orchestration, opset/IR alignment, >2GB external data guards, `CompilerContext` filtering, `SubgraphRewriter` surgery, parametric & commutative `FunctionProto` monomorphization, `OnnxExporter` (`standard`/`ort_quantized`) | `compiler/base.py`, `compiler/pipeline.py`, `compiler/rewriter.py`, `compiler/architectures/fingerprint.py`, `compiler/exporters/` |
| [02_stage1_canonicalization.md](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/02_stage1_canonicalization.md) | `SymbolicShapeEngine`, `StaticFolder`, E-Graph saturation, TFLite `INT64<->INT32` cast cleanup, algebraic/structural cleanups, `optimize_function_bodies`, `Conv+BN` folding, activation/norm/linear canonicalization | `compiler/symbolic_shape.py`, `compiler/passes/canonicalization/`, `egraph/` |
| [03_stage2_synthesis.md](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/03_stage2_synthesis.md) | Stage 2 Macro-Block Synthesis strategies (`Attention`, `FeedForward`, `Axial`, modular `MacroBlock` + `_TransformerMacroMixin` + `_VisionAudioMacroMixin`), Core ONNX `RotaryEmbedding`, parametric collapsing, pure-ONNX builders | `compiler/passes/synthesis/`, `compiler/architectures/signature_engine.py` |
| [04_rules_runtime_verification.md](file:///home/jenil-sheth/Desktop/Backup/neuron-toolkit/MEMORY/architecture/04_rules_runtime_verification.md) | Declarative JSON rules engine (`optional` nodes/inputs, `computed_attributes`, `target_nodes`, phased execution), `tools/validate_rules.py`, `HybridRunner`, `CrossVerifier` (bounds inference, multi-trial, expanded node telemetry), `tools/simplify_dir.py` | `rules/`, `runtime/`, `tools/simplify_dir.py`, `tools/validate_rules.py` |

---

## Core Architectural Invariants (Maintenance Rules)

1. **Pure-ONNX `FunctionProto` Discipline (Zero `torch.onnx.export` in Passes)**:
   - Compiler canonicalization and synthesis passes must construct `"neuron.functions"` `FunctionProto`s cleanly using `onnx.helper` + `ensure_specialized_function_proto` (or `canonicalize_subgraph_nodes`), never `torch.onnx.export` (`compiler/function_builder.py` is deprecated).
   - **Standard ONNX (`""` / `"ai.onnx"`)** and **Microsoft ORT (`"com.microsoft"`)** operators are preferred whenever supported natively at `LATEST_OPSET` (e.g., `Gelu`, `HardSwish`, `Mish`, `Softmax`, `LayerNormalization`, `GroupNormalization`, `RMSNormalization`, 4D/3D `RotaryEmbedding`, `ScaledSiLU`, `SkipLayerNormalization`, `SkipSimplifiedLayerNormalization`).
   - **`"neuron.functions"`** stores expandable composite/fallback `FunctionProto`s (Netron-inspectable); **`"custom.pytorch"`** is reserved strictly for explicit atomic PyTorch fallback ops executed by `OpRegistry`.
2. **Object-Identity Graph Surgery**: Always track and drop nodes by Python `id(node)`, never by `node.name`. Materialize `list(graph.node)` once when dropping by `id(node)`.
3. **Shape Inference Isolation & Symbolic Propagation**: Strip `"custom.pytorch"` stub `FunctionProto`s on a temporary copy before `onnx.shape_inference.infer_shapes`, and layer `SymbolicShapeEngine` on top for dynamic `Shape`/`Gather`/`Slice`/`Concat` dims without leaking static buffer sizes on dynamic `Slice` axes.
4. **>2GB External Tensor Safety**: Guard deep-copy (`clone_model_preserving_external`), `shape_inference`, `StaticFolder`, and export (`save_as_external_data`) with `is_external_tensor` and byte-size checks.
5. **Topological, Opset & IR Consistency**: Every rewrite pass must maintain topological order (`toposort_graph`), align `model.ir_version` via `_align_ir_version_to_opset`, and register all custom domains in `model.opset_import`.
