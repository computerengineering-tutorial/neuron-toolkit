# 3-Stage Compiler Pipeline & Pass Optimization

The `neuron_toolkit.compiler` package provides an enterprise-grade 3-stage optimization pipeline designed to canonicalize, synthesize, and export ONNX computational graphs for both Netron visual inspection and high-performance execution runtimes.

---

## Architecture Overview

The compiler pipeline decomposes neural network subgraphs through three orchestrated stages:

```
                ┌──────────────────────────────────────────────┐
                │             Input ONNX / IR Model            │
                └──────────────────────┬───────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: MICRO-CANONICALIZATION                                             │
│ - GraphAnalysisContext + SymbolicShapeEngine: Opset-aware symbolic shapes   │
│ - StaticFolder: Deterministic static evaluation (RNG/non-det guarded)       │
│ - EGraphCanonicalizer: Algebraic saturation (Div*Reciprocal, Neg, Identity) │
│ - ShapeCanonicalizer: Cast folding, TFLite INT64<->INT32, Pad-Conv, CSE/DCE │
│ - NormCanonicalizer: Conv+BN folding, LayerNorm, RMSNorm, GroupNorm         │
│ - ActivationCanonicalizer: Decomposed GELU, SiLU, HardSwish, Mish, Relu6   │
│ - MathCanonicalizer: Continuous constant arithmetic collapse, Gemm/Linear   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2: MACRO-BLOCK SYNTHESIS (SubgraphRewriter + neuron.functions)        │
│ - AttentionSynthesizer: SDPA, Packed MHA, SplitQKV, MergeHeads, RoPE, MLA   │
│ - FeedForwardSynthesizer: MLP blocks, SwiGLU, GeGLU fusions                 │
│ - MacroBlockSynthesizer (+ Transformer & VisionAudio Mixins):               │
│   TransformerBlock, MHA, GQA, MoE, Mamba, Swin, ViT, ResidualBlock, Quant   │
│ - AxialSynthesizer: AxialRearrange, Unbind, polymorphic TensorRoute         │
│ - ShapeCanonicalizer.optimize_function_bodies() + FunctionProto dedup       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ STAGE 3: TARGET EXPORT & CODE GENERATION                                    │
│ - OnnxExporter: standard / ort_quantized, >2GB ext data, SymbolicShape      │
│ - PyTorchExporter: HybridRunner lowering & 3-file standalone pytorch_codegen│
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## High-Level Compiler Entry Point: `NeuronCompiler`

The `NeuronCompiler` class provides a unified classmethod interface for one-line graph optimization:

```python
import onnx
from neuron_toolkit.compiler import NeuronCompiler

# Load ONNX model
model = onnx.load("llama_block.onnx")

# Compile with unified production-grade pipeline
compiled_model = NeuronCompiler.compile(
    model,
    rule_ids=None,          # None runs all registered pipeline passes, or specify list
    options=None,           # Optional: e.g. {"max_fixed_point_iters": 5}
)

# Save optimized model
onnx.save(compiled_model, "llama_block_optimized.onnx")

# Targeted micro-resimplification on an isolated subgraph mid-reconstruction:
resimplified = NeuronCompiler.micro_resimplify(
    model,
    rule_ids=["erf_gelu_canonicalization"],
    max_fixed_point_iters=2,
)
```

---

## Detailed Pipeline Driver: `OptimizationPipeline`

For fine-grained control over passes, execution order, and logging, use `OptimizationPipeline` and `CompilerContext`:

```python
from neuron_toolkit.compiler.pipeline import OptimizationPipeline
from neuron_toolkit.compiler.base import CompilerContext

# Instantiate pipeline driver with fixed-point iteration control
pipeline = OptimizationPipeline()

# Create execution context with pass filtering or profiling
context = CompilerContext(
    custom_domain="custom.pytorch",
    rule_ids=None,          # Filter specific passes by ID (e.g. ['erf_gelu', 'rmsnorm'])
)

# Run complete 3-stage optimization with fixed-point convergence
optimized_model = pipeline.run(model, context=context)

# Inspect pass metrics recorded during execution
for pass_name, data in context.stats.items():
    print(f"Pass {pass_name}: nodes {data['nodes_before']} -> {data['nodes_after']} (delta: {data['delta']})")
```

### Iterative Fixed-Point Convergence Engine

Real-world model optimization requires cascading passes: for example, fusing a `Pad` into a `Conv` may expose new opportunities for continuous math collapse or reshape simplification. 

`OptimizationPipeline.run()` employs an iterative fixed-point loop:
1. At the start of each iteration, the compiler records a topological graph signature:
   $$\text{Signature} = \left(|V|, \langle \text{op}_1, \text{op}_2, \dots, \text{op}_{|V|} \rangle, \langle \text{output}_1, \dots, \text{output}_m \rangle\right)$$
2. All Stage 1 and Stage 2 passes are executed sequentially.
3. If the graph topological signature after the iteration matches the signature before the iteration, **fixed-point convergence has been reached**, and the pipeline exits immediately to Stage 3 Target Export without unnecessary iterations (capped at `max_fixed_point_iters=5`).

### Two-Tier Domain Architecture & Unified Compiler Pipeline

`neuron-toolkit` operates under a strict **two-tier domain discipline**:

- **Automatic Modern Opset (`LATEST_OPSET`)**: Probes installed `onnx` and `onnxruntime` versions (`base.py`) so compiled graphs target the highest mutually supported opset.
- **Standard Modern ONNX Operators (`""` / `"ai.onnx"`)**: Emits standard ONNX operators (`LayerNormalization`, `GroupNormalization`, `RMSNormalization`, `Gelu`, `Softmax`) where appropriate.
- **Tier 1 — Atomic Kernels (`"custom.pytorch"`)**: Primitive PyTorch kernels executed natively by `OpRegistry` (`Linear`, `DynamicQuantLinear`, `RMSNorm`, `LayerNorm`, `GroupNorm`, `ScaledDotProductAttention`, `RotaryEmbedding`, `SplitQKV`, `MergeHeads`, `Gelu`, `SiLU`, `HardSwish`, `Mish`, `Relu6`, `LogitsSoftCap`, `AxialRearrange`, `TensorRoute`, `Unbind`, `DifferentialAttention`). Pass `options={"emit_primitive_functions": False}` to omit primitive `custom.pytorch` `FunctionProto`s on export.
- **Tier 2 — Composite Architecture Modules (`"neuron.functions"`)**: Macro-blocks (`MultiHeadAttention`, `GroupedQueryAttention`, `TransformerBlock`, `FeedForward`, `FeedForwardSwiGLU`, `SqueezeExcitation`, `SpatialGatingUnit`, `HighwayBlock`, `ResidualBlock`, `MoEBlock`, `MambaSSM`, `ShiftedWindowAttention`, `ViTPatchEmbedding`, `MultiHeadLatentAttention`, etc.) are synthesized strictly under `FUNCTION_DOMAIN = "neuron.functions"` with formal Netron-expandable `FunctionProto` definitions in `model.functions`.
- **Hybrid Runtime Interop**: `HybridRunner` (`PyTorchRunner` alias) delegates standard ONNX ops to ONNX Runtime, executes `custom.pytorch` primitives on PyTorch, and expands hybrid `"neuron.functions"` `FunctionProto`s internally.

---

## Stage 1: Micro-Canonicalization Passes

Located in `neuron_toolkit.compiler.passes.canonicalization`:

### 1. `ActivationCanonicalizer`

Canonicalizes non-linear mathematical expansions into standardized primitives:

- **GELU (ERF)**: Fuses the standard 7-node Gaussian Error Linear Unit decomposition:
  $$\text{GELU}(x) = 0.5 \cdot x \cdot \left(1 + \text{Erf}\left(\frac{x}{\sqrt{2}}\right)\right)$$
  Replaces `Div(\sqrt{2}) \to \text{Erf} \to \text{Add}(1) \to \text{Mul}(x) \to \text{Mul}(0.5)` with `Gelu` or `custom.pytorch::Gelu`.
- **GELU (Tanh Approximation)**: Fuses the 10-node polynomial approximation:
  $$\text{GELU}_{\text{tanh}}(x) = 0.5 \cdot x \cdot \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \cdot (x + 0.044715 \cdot x^3)\right)\right)$$
  Emits `Gelu(approximate='tanh')`.
- **SiLU / Swish**: Fuses $x \cdot \sigma(x)$ (`Mul(x, Sigmoid(x))`) into `custom.pytorch::SiLU`.
- **HardSwish**: Fuses $x \cdot \frac{\text{Clip}(x + 3, 0, 6)}{6}$ into `custom.pytorch::HardSwish`.
- **Relu6**: Fuses $\text{Clip}(x, 0, 6)$ into `Relu6`.
- **Mish**: Fuses $x \cdot \tanh(\text{Softplus}(x))$ into `custom.pytorch::Mish`.
- **Softmax**: Fuses decomposed numerically stable softmax expansions:
  $$\text{Softmax}(x) = \frac{\exp(x - \max(x))}{\sum \exp(x - \max(x))}$$
  Replaces `ReduceMax \to \text{Sub} \to \text{Exp} \to \text{ReduceSum} \to \text{Div}` with standard `Softmax(axis=-1)`.

### 2. `MathCanonicalizer`

Canonicalizes matrix multiplication, Gemm, Einsum, and continuous math chains:

- **Linear Fusion**: Fuses $\text{MatMul}(X, W) + B$ or $\text{Gemm}$ into `custom.pytorch::Linear(X, W, B)` (preserving uniform 2/3-input arities).
  > [!IMPORTANT]
  > **Shared Weight Deduplication**: When multiple linear projections share the same transposed weight matrix, `MathCanonicalizer` inspects existing initializers before appending `w_name_transposed`, avoiding duplicate tensor definitions.
- **Reciprocal Multiplication Folding (`apply_reciprocal_mul_fold`)**: Collapses `Mul(x, Reciprocal(v))` into canonical `Div(x, v)`.
- **Continuous Math Collapse**: Collapses chains of elementwise constant arithmetic (`Add`, `Sub`, `Mul`, `Div`, `Pow`, `Sqrt`) into folded constants or specialized expressions stored directly in node docstrings.

### 3. `NormCanonicalizer`

Normalizes standard and custom normalization primitives across ONNX opset versions:

- **RMSNorm**: Detects Root Mean Square Normalization:
  $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}} \odot \gamma$$
  Replaces `Pow(2) \to \text{ReduceMean} \to \text{Add}(\epsilon) \to \text{Sqrt} \to \text{Div} \to \text{Mul}(\gamma)` with standard ONNX `RMSNormalization` (Opset 23+) or `custom.pytorch::RMSNorm`.
- **LayerNorm**: Detects mean/variance normalization and emits standard `LayerNormalization` (Opset 17+) or `custom.pytorch::LayerNorm`.
- **GroupNorm**: Fuses group-channel reshape, instance normalization, and affine scales into standard `GroupNormalization` (Opset 21+).
- **SkipNorm Fusion**: Fuses residual skip additions immediately preceding normalization into `SkipSimplifiedLayerNormalization` or `SkipLayerNormalization`.

### 4. `ShapeCanonicalizer`

Optimizes tensor topology and constants:

- **Pad-Conv Fusion (`apply_pad_conv_fusion`)**: Fuses explicit 1D, 2D, and 3D `Pad` operations (including `Constant` node pads and Opset 18+ `axes` tensors) immediately preceding `Conv` nodes into the `Conv` `pads` attribute when mode is `constant` with fill `0`.
- **Consecutive Reshape Collapsing (`apply_reshape_collapsing`)**: Fuses consecutive reshapes ($X \to \text{Reshape}(S_1) \to \text{Reshape}(S_2) \implies X \to \text{Reshape}(S_2)$) when intermediate tensors have single fan-out, eliminating redundant layout re-indexing operations.
- **Squeeze-Unsqueeze Cancellation (`apply_squeeze_unsqueeze_cancellation`)**: Detects and cancels adjacent inverse squeeze and unsqueeze pairs operating along the same axes, restoring direct tensor flow.
- **Redundant Cast Elimination (`apply_redundant_cast_elimination`)**: Detects redundant data type conversions (casts where the source tensor already matches the target `to` data type or back-to-back identical casts) and replaces consumer inputs directly with the pre-cast tensor.
- **Common Subexpression Elimination (CSE)**: Deduplicates identical nodes producing identical outputs.
  > [!TIP]
  > **Exposed Output Safeguard**: CSE preserves any constant node whose output is explicitly listed in `graph.output`.
- **Dead Code Elimination (DCE)**: Recursively removes unreachable nodes without mutating model inputs or outputs. Correctly traverses nested control-flow subgraphs (`If.then_branch`, `Loop.body`).
- **Cast-Initializer Folding**: Pre-casts static weight initializers at compile-time and eliminates runtime `Cast` operators, correctly collecting references across nested control-flow subgraphs.
- **Transpose Cancellation**: Fuses consecutive inverse permutations ($\text{Transpose}(P_1) \to \text{Transpose}(P_2)$).

### 5. `StaticFolder` & `EGraphCanonicalizer`

- **`StaticFolder`**: Evaluates deterministic standard-ONNX constant subgraphs and identity `ScatterND` updates while explicitly guarding against non-deterministic RNG ops (`RandomUniform*`, `RandomNormal*`, `Bernoulli`, `Multinomial`, `Dropout`, `Unique`).
- **`EGraphCanonicalizer`**: Runs bounded E-Graph equality saturation (`IdentityRule`, `DivReciprocalRule`, `DoubleUnaryRule`) at Stage 1 entry to collapse algebraic identities and `Mul(x, Reciprocal(v)) -> Div(x, v)` before pattern matching.

---

## Stage 2: Macro-Block Synthesis Passes

Located in `neuron_toolkit.compiler.passes.synthesis`:

### 1. `AttentionSynthesizer`

- **ScaledDotProductAttention (SDPA)**: Fuses scaled dot-product attention subgraphs:
  $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{Q K^T}{\sqrt{d}} + M\right) V$$
  Replaces `MatMul \to \text{Div} \to \text{Add(Mask)} \to \text{Softmax} \to \text{MatMul}` with `custom.pytorch::ScaledDotProductAttention`.
- **Gemma-2 Logits Soft-Capping (`apply_gemma2_softcapping_fusion`)**: Fuses attention score capping sequences:
  $$\text{Scores}_{\text{capped}} = \text{cap} \cdot \tanh\left(\frac{Q K^T}{\sqrt{d} \cdot \text{cap}}\right)$$
  Replaces `Div(cap) \to \text{Tanh} \to \text{Mul(cap)}` with monolithic `custom.pytorch::LogitsSoftCap(scores, cap=...)`.
- **DeepSeek Multi-Head Latent Attention (MLA) (`apply_deepseek_mla_fusion`)**: Synthesizes DeepSeek-V2 / DeepSeek-V3 low-rank KV compression and decoupled RoPE key projections:
  $$c_{KV} = X W_{DKV}, \quad K_C = c_{KV} W_{UK}, \quad V = c_{KV} W_{UV}, \quad K_R = \text{RoPE}(X W_{KR})$$
  Fuses down-projection and up-projection into `custom.pytorch::MultiHeadLatentAttention_KVProjection`.
- **SplitQKV**: Fuses joint projection unbinding or slicing into `custom.pytorch::SplitQKV`.
- **MergeHeads**: Fuses multi-head transpose and reshape operations (`Transpose(0, 2, 1, 3) \to \text{Reshape}`) into `custom.pytorch::MergeHeads`.
- **RotaryEmbedding (RoPE)**: Fuses rotary frequency slicing, sign inversion, and complex coordinate rotation into `custom.pytorch::RotaryEmbedding`. Supports partial head dimensions.

### 2. `FeedForwardSynthesizer`

- **FeedForward (GELU MLP)**: Fuses `RMSNorm -> Linear -> Gelu -> Linear` into monolithic `neuron.functions::FeedForward` with content-hashed `FunctionProto` attachments.
- **FeedForwardSwiGLU**: Fuses modern LLaMA-style FFN blocks:
  $$\text{SwiGLU}(x) = (\text{Linear}_{\text{gate}}(x) \odot \text{SiLU}(\text{Linear}_{\text{up}}(x))) \cdot W_{\text{down}}$$
  Replaces `RMSNorm \to (\text{Linear} \cdot \text{SiLU}) \cdot \text{Linear} \to \text{Linear}` with `neuron.functions::FeedForwardSwiGLU`.

### 3. `MacroBlockSynthesizer`

Synthesizes high-level neural blocks strictly under `FUNCTION_DOMAIN = "neuron.functions"` using `SubgraphRewriter` (`id(node)` tracking and bounded closed-subgraph extraction):

- **SpatialGatingUnit (SGU)**, **HighwayBlock**, **SqueezeExcitation** (preserving `ReduceMean` `axes`), **DeepMLP_Norm_Act**, **ResidualBlock**, **AudioLogMelCompressor**
- **Transformer & Attention Composites**: `MultiHeadAttention`, `GroupedQueryAttention`, `GatedMultiHeadAttention`, `TransformerBlock`
- **Modern Sequence & Vision Architectures**: `MoEBlock`, `MambaSSM`, `ShiftedWindowAttention`, `ViTPatchEmbedding`, `MultiHeadLatentAttention`, `MultiFieldEmbedding`, `AttentionKeyPaddingMask`, `SequenceClassifierHead`, `MultiTaskDecoderHead`

### 4. `AxialSynthesizer`

Synthesizes speech and multidimensional attention blocks (Conformer, DiT):

- **AxialRearrange**: Fuses frequency-to-time, time-to-conv, and channel rearrangements.
- **TensorRoute**: Fuses `Gather` + `Slice` index routing with `keepdims` parity (monomorphizing heterogeneous routing configs into `"neuron.functions"`).
- **Unbind**: Fuses multi-slice singletons into unified tensor unbinding operations.

---

## Stage 3: Target Exporters

Located in `neuron_toolkit.compiler.exporters`:

### `OnnxExporter`

Finalizes exported models under `LATEST_OPSET` (`base.py`) with `_align_ir_version_to_opset`, supports `options={"target": "ort_quantized"}` (lowering `QuantizedLinear*` to `com.microsoft::DynamicQuantizeMatMul`), prunes unused `FunctionProto`s (`prune_unused_functions`), topologically sorts `model.graph.node`, backfills `SymbolicShapeEngine` shapes, registers used custom domains, supports `options={"emit_primitive_functions": False}`, and writes `>2GB` models via `save_as_external_data=True`.

```python
from neuron_toolkit.compiler.exporters.onnx_exporter import OnnxExporter

exporter = OnnxExporter(mode="function_proto")
final_model = exporter.export(model, output_path="exported_model.onnx")
```

### `PyTorchExporter` & 3-File Standalone Codegen (`pytorch_codegen.py`)

Compiles the optimized ONNX model into an executable `HybridRunner` (`PyTorchRunner` alias), or synthesizes a **standalone 3-file PyTorch project** (`<model>.py`, `<model>_onnx_loader.py`, `test_<model>_parity.py`) via `PyTorchExporter.export_source()` / `generate_decoupled_pytorch_project()` (`PyTorchOpEmitterRegistry`):

```python
from neuron_toolkit.compiler.exporters.pytorch_exporter import PyTorchExporter
import numpy as np

exporter = PyTorchExporter()
runner = exporter.export(model)

# Run inference directly with PyTorch tensors or NumPy arrays
outputs = runner.run({"input_ids": np.zeros((1, 128), dtype=np.int64)})

# Or synthesize standalone 3-file PyTorch code + loader + parity test:
files, code_bundle = exporter.export_source(model, output_dir="reconstructed/", model_name="my_model")
print(f"Deterministic op coverage: {code_bundle.auto_coverage_ratio:.1%}")
```

---

## Real-World Optimization Benchmarks

Evaluated on deep learning architectures from `.helper/models/` and `.temp/diffrent_models/`:

| Model Architecture | Unoptimized Nodes | Optimized Nodes | Nodes Eliminated | Reduction % | Active Fused Ops |
| --- | --- | --- | --- | --- | --- |
| **Axial Conformer (Model 1)** | 4,740 | 2,342 | 2,398 | **50.6%** | `RMSNorm`, `Gelu`, `AxialRearrange`, `CSE` |
| **Gated MLP Vision (Model 2)** | 490 | 112 | 378 | **77.1%** | `Linear`, `Gelu`, `CastFolding` |
| **LLaMA Transformer Block** | 128 | 42 | 86 | **67.2%** | `RMSNorm`, `FeedForwardSwiGLU`, `SDPA`, `RoPE` |
| **Diffusion DiT Block** | 215 | 88 | 127 | **59.1%** | `AdaLayerNorm`, `ScaledDotProductAttention`, `Linear` |
| **Mamba SSM Block** | 184 | 64 | 120 | **65.2%** | `SelectiveScan`, `Conv1D_Gate`, `SiLU` |
