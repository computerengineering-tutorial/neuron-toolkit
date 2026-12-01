# Hybrid ONNX + PyTorch Runtime & Differential Cross-Verification

The `neuron_toolkit.runtime` package provides `HybridRunner` (with `PyTorchRunner` as a backward-compatible alias) to execute compiled ONNX models combining standard ONNX operators, `"custom.pytorch"` PyTorch kernels, and expandable `"neuron.functions"` `FunctionProto` modules, alongside `CrossVerifier` for automated numerical parity checks.

---

## Hybrid Execution Architecture

When `NeuronCompiler.compile()` optimizes a model, the resulting graph contains three categories of operators:

1. **Standard ONNX ops (`""`, `"ai.onnx"`, `"com.microsoft"`) & pure-ONNX `FunctionProto`s**: Executed in C++ by **ONNX Runtime** (`ort.InferenceSession`).
2. **Atomic `"custom.pytorch"` primitives**: Executed on **PyTorch** via `OpRegistry` (`global_registry`).
3. **Hybrid `"neuron.functions"` `FunctionProto`s** (composite architecture blocks calling `custom.pytorch` ops inside their bodies): Iteratively inlined into an internal execution copy (`_exec_model`) by `HybridRunner` with strict lexical isolation, leaving the user's original `ModelProto` untouched.

```
  Input ModelProto (standard ONNX + custom.pytorch + neuron.functions)
         │
         ▼
  HybridRunner._expand_functions_in_exec_model()
   ├─ Strips custom.pytorch stub protos before shape inference
   └─ Iteratively inlines hybrid neuron.functions FunctionProtos
         │
         ▼
  HybridRunner._build_stages()  (toposort with backend affinity)
   ├─ ORT Stage  ──► ort.InferenceSession (cached by (dtype_sig, rank_sig))
   └─ PyTorch Stage ──► OpRegistry handlers (custom.pytorch)
```

---

## Executing Models with `HybridRunner`

```python
import onnx
import numpy as np
from neuron_toolkit.runtime.runner import HybridConfig, HybridRunner, PartitionPolicy

# Load compiled model containing standard ONNX, custom.pytorch, and neuron.functions
model = onnx.load("compiled_llama.onnx")

# Initialize HybridRunner on CPU or CUDA
config = HybridConfig(
    policy=PartitionPolicy.AUTO_FALLBACK,
    device="cpu",
    ort_providers=["CPUExecutionProvider"],
)
runner = HybridRunner(model, config=config)

# Execute with NumPy arrays or torch.Tensor inputs (dynamic shapes & ranks supported)
inputs = {
    "hidden_states": np.random.randn(2, 64, 4096).astype(np.float32)
}
outputs = runner.run(inputs)

print("Output shape:", outputs["output"].shape)
print("Stages executed:", runner.last_profile["stages_count"])
```

> [!NOTE]
> `PyTorchRunner` is preserved as a direct subclass alias of `HybridRunner` for backward compatibility.

### Dynamic Rank & Dtype Session Caching

ORT stages compile lazily when input shapes/dtypes are symbolic, caching compiled `ort.InferenceSession` instances per stage by `(dtype_sig, rank_sig)`. Repeated calls with different batch sizes, sequence lengths, or tensor ranks reuse or compile rank-matched sessions cleanly.

---

## Custom Operator Registry: `OpRegistry`

`OpRegistry` strictly maps atomic `"custom.pytorch"` kernels (no built-in standard ONNX fallback ops, which always run on ONNX Runtime):

```python
import torch
from neuron_toolkit.runtime.registry import CUSTOM_PYTORCH_DOMAIN, OpRegistry

registry = OpRegistry()

@registry.register(CUSTOM_PYTORCH_DOMAIN, "MyCustomOp")
def my_custom_handler(inputs: list[torch.Tensor], attrs: dict) -> torch.Tensor:
    x, scale = inputs[0], inputs[1]
    bias = attrs.get("bias", 0.0)
    return x * scale + bias
```

Built-in `"custom.pytorch"` operators registered on `global_registry` include:
- **Activations & Math**: `Gelu`, `SiLU`, `Swish`, `HardSigmoid`, `HardSwish`, `Mish`, `Relu6`, `LeakyRelu`, `Math` (safe AST evaluator)
- **Linear & Quantized**: `Linear`, `DynamicQuantLinear`
- **Normalizations**: `RMSNorm`, `LayerNorm`, `LayerNormalization`, `GroupNorm`, `InstanceNorm1d`, `SkipLayerNormalization`, `SkipRMSNorm`, `SkipSimplifiedLayerNormalization`
- **Attention & Sequence**: `Attention`, `ScaledDotProductAttention`, `ScaledDotProductAttentionWithMask`, `DifferentialAttention`, `GatedUnit`, `LogitsSoftCap`, `SoftmaxMatMul`, `SplitQKV`, `MergeHeads`, `RotaryEmbedding`, `PartialRotaryEmbedding`, `MultiHeadLatentAttention_KVProjection`
- **Tensor Routing & Layout**: `AxialRearrange`, `TensorRoute`, `IndexSelect`, `Unbind`

---

## Differential Testing with `CrossVerifier`

`CrossVerifier` compares the original reference model (executed on ONNX Runtime) against the simplified/compiled model (executed on `HybridRunner`) within strict tolerance thresholds. It delegates safe `Gather`/`OneHot` index-bound inference, `Where` binary mask generation, and `Conv` spatial minimums to `neuron_toolkit.eval.input_specs.infer_model_input_specs`, automatically handles `>2GB` external data verification, and adapts tolerances when quantization ops (`DynamicQuantizeLinear`/`QuantizeLinear`) are present:

```python
from neuron_toolkit.runtime.cross_verifier import CrossVerifier

verifier = CrossVerifier(
    original_model="llama_raw.onnx",
    simplified_model="llama_optimized.onnx",
    rtol=1e-4,
    atol=1e-4,
    min_cosine_similarity=0.9999,
)

# Run multi-trial seeded parity checks
report = verifier.verify(trials=3, seed=42)
print(report.summary())
assert report.all_passed
```

### Verification Report Metrics

```python
print(f"Original Nodes:   {report.original_nodes}")
print(f"Simplified Nodes: {report.simplified_nodes}")
print(f"Expanded Nodes:   {report.expanded_nodes} (neuron.functions sum: {report.function_inner_nodes_sum})")
print(f"Nodes Eliminated: {report.eliminated_nodes} ({report.reduction_percentage:.1f}% reduction)")
print(f"Custom Ops Ratio: {report.custom_ratio:.1f}%")

for fname, calls, inner_cnt in report.function_def_details:
    print(f"  - {fname}: calls={calls}, inner_nodes={inner_cnt}")

for output_name, metric in report.metrics.items():
    print(f"Output {output_name} {metric.shape}: max_diff={metric.max_abs_diff:.3e}, cos={metric.cosine_similarity:.6f}")
```

For batch directory simplification + verification, use `python3 tools/simplify_dir.py <dir> --target [standard|ort_quantized] --trials 3 --seed 42`.
