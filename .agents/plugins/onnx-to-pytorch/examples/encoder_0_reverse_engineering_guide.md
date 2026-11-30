# ONNX-to-PyTorch Reverse-Engineering Guide & Code Taste Sample

**Plugin Reference Sample**: `examples/sample_conformer_encoder.py` (inside this plugin)  
**Target Style**: Decoupled 3-file project (`<model>.py`, `<model>_onnx_loader.py`, `test_<model>_parity.py`), zero `onnx`/`neuron_toolkit` imports in `<model>.py`, `ModelConfig` + `from_pretrained()` + `.to_float()`, bottom-up verified with `@test_from_onnx`, and signed off by `onnx-auditor`.

---

## 1. End-to-End Reverse-Engineering Strategy (6-Phase Progressive Funnel)

When facing an unfamiliar simplified ONNX model (especially TFLite-converted graphs with long hierarchical names and custom `neuron.functions`), the biggest trap is **reading the whole expanded graph** — which blows up context tokens and obscures architecture behind 500+ reshape/cast glue ops.

Instead, follow the **6-Phase Progressive Funnel**:

```mermaid
flowchart LR
    P0["Phase 0: Triage + DAG\n(overview + profile + quant-summary + probe-shapes + init-dag)"] --> P1["Phase 1: Cluster Collapse\n(Lite-ML similarity + git diff + paginated inspect-top)"]
    P1 --> P2["Phase 2: Bottom-Up IR\n(leaves -> micro-resimplify -> composites)"]
    P2 --> P3["Phase 3: Decoupled 3-File Codegen\n(scaffold --split + ModelConfig + from_pretrained + .to_float)"]
    P3 --> P4["Phase 4: Auto-Repair Verification\n(@test_from_onnx + bisect + eval-edge + diff-onnx-vs-pt)"]
    P4 --> P5["Phase 5: Zero-Trust Independent Audit\n(audit_reconstruction.py -> audit_receipt.json -> memory_store)"]
```

---

### Phase 0: Macro Triage, Live Shape Probing & Memory DAG Init
**Commands**:
```bash
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py overview <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py profile <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py quant-summary <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py probe-shapes <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py init-dag <slug> <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py query <slug>
```
*(Add `--expand-subgraphs` to `overview` if the model contains `If`/`Loop`/`Scan` control-flow ops.)*

**What this immediately revealed (Observed Facts on `encoder_0_simplified.onnx`)**:
1. `Top-level nodes: 58 | Initializers: 163 | Custom Functions: 7`
2. `total_params=23,011,501 | total_macs=18,874,392 | total_flops=37,748,933` (via `FLOPsProfiler`, which recurses into `neuron.functions::*`).
3. Largest initializers showed the exact tensor anatomy without reading raw weights:
   - `token_emb`: `shape=[8000, 512]`, `dtype=int8` (Embedding table)
   - `ff0`: `shape=[512, 2048]`, `dtype=int8` (FFN expand)
   - `ff1`: `shape=[2048, 512]`, `dtype=int8` (FFN project)
4. `quant-summary` showed **13 top/mid-level quantized ops**: 1 `DequantizeLinear` on token embeddings + 2 `DynamicQuantizeMatMul` per FFN across 6 layers (plus 4 inside each `RelativeMultiHeadAttention`, discovered via `fn-bindings`).
5. `probe-shapes` captured live ONNX Runtime tensor shapes across all internal edges, preventing shape guesswork later.

> **Why start with `overview` + `profile` + `probe-shapes` + `init-dag`?**  
> Within 1 tool round-trip, you know the entire parameter budget (`23.0M`), quantization layout, live tensor shapes, and a topological work queue (`memory_store.py next <slug>`).

---

### Phase 1: Collapse Variants with Lite-ML Clusters + Paginated IR
From `overview`, the 7 `neuron.functions` collapsed into **4 Similarity Clusters**:

| Cluster | Representative | Variants | Similarity | Structural Decision (Reasoning) |
| :--- | :--- | :--- | :--- | :--- |
| **Cluster 3** | `PositionalSinCosEmbedding` | 1 variant (6 inner nodes, 1 call) | — | Standalone leaf module (`PositionalSinCosEmbedding`). |
| **Cluster 0** | `GatedUnit_Relu_Op_3c3a6d0e` | 1 variant (2 inner nodes, 3 calls) | — | Standalone leaf module (`GatedUnitRelu`). |
| **Cluster 1** | `RelativeMultiHeadAttention_Op_6ad21ffc` | `_Op_6ad21ffc`, `_d2f4706b` (72 nodes each) | **99.4%** (`wl=1.00, seq=0.99`) | Diff (`[42..50]`) only swapped the topological scheduling order of `Reshape(t_32)` vs `Reshape(t_31) + Add(in_23)`. Mathematically identical -> **1 PyTorch class** (`RelativeMultiHeadAttention`). |
| **Cluster 2** | `TransformerBlock_Op_4cd9d85d` | `_Op_4cd9d85d` (3 calls), `_Op_574a3978` (2 calls), `_c4b07d95` (1 call) | **83.7%–84.2%** | Diffs showed `_Op_574a3978` uses Attention `_d2f4706b` (same math), while `_c4b07d95` (layer 5) replaces node `[10] SkipLayerNormalization` with `Add` and drops the last LN weights (`45` inputs vs `47`) -> **1 parameterized class** `TransformerBlock(with_final_norm=...)`. |

For top-level glue inspection, paginate rather than dumping everything at once:
```bash
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py inspect-clusters <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py inspect-top <model.onnx> --stage 0
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py scaffold <model.onnx> --output <out>/<model>.py --split
```

---

### Phase 2: Bottom-Up Topological IR Inspection (Leaves -> Composites -> Top-Level)
Work strictly in `memory_store.py next <slug>` dependency order:

1. **Leaf 1 — `GatedUnit_Relu_Op_3c3a6d0e` (2 nodes)**:
   ```text
   [0] Relu(gate) -> (g)
   [1] Mul(x, g) -> (y)
   ```
   **PyTorch**: `return x * F.relu(gate)`.

2. **Leaf 2 — `PositionalSinCosEmbedding` (6 nodes)**:
   ```text
   [0] Unsqueeze(in_0, [2]) -> (t_0)          # [1, T] -> [1, T, 1]
   [1] Mul(t_0, in_2[FLOAT[1, 1, 256]]) -> (t_1)
   [2] Cos(t_1) -> (t_3)
   [3] Sin(t_1) -> (t_2)
   [4] Concat(t_2, t_3) -> (t_4) {axis=2}     # sin THEN cos! -> [1, T, 512]
   [5] Reshape(t_4, in_3) -> (out_0)
   ```
   > **Detail matters (`sin` vs `cos` order & no `.tolist()`)**: Node `[4]` concatenates `t_2` (`Sin`) *first*, then `t_3` (`Cos`). And because `emb` already has shape `[1, T, 512]`, `PositionalSinCosEmbedding.forward(self, pos)` needs **zero** `target_shape.tolist()` calls!

3. **Composite Attention — `RelativeMultiHeadAttention_Op_6ad21ffc` (72 nodes)**:
   - `x` arrives as **time-major** `[T, B, 512]`.
   - Four `DynamicQuantizeMatMul` projections (`v_proj`, `k_proj`, `q_proj`, `out_proj`), with `q_proj` scaled channel-wise by `q_scale` (`Softplus_1`, `[128]`).
   - Scaled dot-product (`* 1/sqrt(128)`), broadcast mask (`-0.7 * float32_max`), and `Softmax(dim=-1)`.

4. **Composite Block — `TransformerBlock` (11 nodes) — `SkipLayerNormalization` Case Study**:
   - `com.microsoft::SkipLayerNormalization(in_0, t_0, in_31, in_32) -> (t_2, '', '', t_1)` outputs **4 tensors**: `[0]=normalized`, `[1]=mean`, `[2]=inv_std`, **`[3]=input_skip_bias_sum` (`x + attn`, BEFORE `norm1`!)**.
   - Node `[10]` consumes **`t_1`** (output `[3]`, the *un-normalized* residual `x + attn`), while the FFN branch (`[2]`) consumes **`t_2`** (output `[0]`, the *normalized* tensor)!
   - Strip TFLite lowering artifacts: `TransformerBlock` inside ONNX passes `in_39` (`ff_mask_zero`, all zeros) to `Add` nodes; strip `ff_mask_zero` from the PyTorch `forward(x, attn_mask, ff_mask_keep)` signature and pass `input_ports=[0, 3, 4]` to `@test_from_onnx`.

*(Tip: If any isolated subgraph still contains unfused glue like `Shape -> Gather -> Unsqueeze -> Concat -> Reshape`, run `onnx_harness.py micro-resimplify <model.onnx> --rules ...` before writing code.)*

---

## 2. The Decoupled 3-File Architecture & Strict Code Taste

Every reconstructed project MUST be cleanly split into **3 decoupled files** (generated via `scaffold --split` or `PyTorchExporter().export_source(...)`):

| File | Responsibility | Strict Imports & API Rules |
| :--- | :--- | :--- |
| `<model>.py` | Pure standalone PyTorch architecture | **ZERO** `onnx`, `onnxruntime`, or `neuron_toolkit` imports. Must define `ModelConfig` (`@dataclass`), `from_pretrained(cls, model_dir)` (`strict=True` reload from `_config.json` + `.safetensors`), and `.to_float()`. |
| `<model>_onnx_loader.py` | ONNX weight extraction & checkpoint export | Uses `NeuronGraph`, `NeuronQuery`, `FunctionCallSite` (`extract_quantized_linears`, `extract_static_quantized_linears`, `extract_layernorms`, `extract_embeddings`) to populate `<model>` and save `.safetensors` + `_config.json`. Never hardcodes weight dict keys. |
| `test_<model>_parity.py` | Declarative block + end-to-end verification | Uses `@test_from_onnx`, `OnnxVerificationSuite`, and `strict=True` cold-start reload tests. |

### Strict Code Taste Checklist
1. **Zero `.tolist()`, `.item()`, `.numpy()`, `print()`, or unbuffered `torch.tensor(...)` inside `forward()`** — keeps `torch.export` and `torch.compile` clean.
2. **Dynamic Batch (`B > 1`)**: Never hardcode `batch_size=1` in `reshape` / `view` when batch axes are symbolic.
3. **Strip Lowering Artifacts**: Remove redundant TFLite/ORT glue inputs like `ff_mask_zero` from PyTorch `forward()` signatures (pass `input_ports=[...]` to `@test_from_onnx` to align).
4. **Reuse `pytorch_blocks`**: Use or export (`export_standalone_blocks`) vetted blocks from `neuron_toolkit.eval.pytorch_blocks` rather than re-inventing `DynamicQuantizedLinear`, `ScaledDotProductAttention`, `FeedForwardSwiGLU`, etc.
5. **Quantization Fidelity + Float Export**: Keep `simulate_dynamic_quant=True` by default for ORT parity, and provide `.to_float()` (`convert_to_float_modules(self)`) to convert to clean float32 `nn.Linear`/`nn.Conv2d`.

---

## 3. Structured Auto-Repair & Zero-Trust Independent Audit

### Max-2-Retry Auto-Repair Loop
Never guess blindly when a test fails:
- `shape_match=False` -> run `probe-shapes` and check `Reshape`/`Transpose` axes.
- `cos ~ 1.0` & `max_diff > atol` -> check `DynamicQuantizedLinear`, QDQ per-axis scales, `BiasGelu` bias, or norm `epsilon`.
- `cos < 0.99` -> run `bisect`, `eval-edge <edge>`, and `diff-onnx-vs-pt --edge <edge> --expr <...>`.
- After **2 failed attempts** (`retry_limit_reached=True` in `blocks.json`), stop editing and escalate with bisection telemetry.

### Zero-Trust Auditor Gate (`onnx-auditor`)
Self-written tests alone cannot mark `<top_level>` as `verified`. Always run the independent auditor to generate a SHA-256 signed `audit_receipt.json`:
```bash
PYTHONPATH=src python3 <out>/<model>_onnx_loader.py <model.onnx> --out-dir <out>/ckpt
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/audit_reconstruction.py \
  <out>/<model>.py \
  --weights <out>/ckpt/<model>.safetensors \
  --config <out>/ckpt/<model>_config.json \
  --simplified-onnx <model.onnx> \
  --check-export \
  --receipt-out .neuron_memory/<slug>/audit_receipt.json

PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py save-block \
  <slug> --block "<top_level>" --status verified --snippet-file <out>/<model>.py \
  --metrics '{"status":"audited"}' --receipt .neuron_memory/<slug>/audit_receipt.json
```
The auditor independently verifies:
1. **AST Purity**: `<model>.py` has zero forbidden imports (`onnx`, `onnxruntime`, `neuron_toolkit`) and zero forbidden `forward()` calls (`.tolist()`, `.item()`, `.numpy()`, `print()`, unbuffered `torch.tensor()`).
2. **Cold-Start `strict=True` Reload**: Instantiates via `from_pretrained(checkpoint_dir)` in a clean namespace.
3. **Adversarial Multi-Shape ORT Fuzzing**: Sweeps normal, zeros, high-magnitude, asymmetric mask, and boundary-index inputs across dynamic batch/seq shapes.
4. **Exportability**: Checks `torch.export.export` / `torch.jit.trace` compatibility.

---

## 4. Verification Checklist & Observed Parity

Run both standalone and `pytest` on the reference sample:
```bash
NEURON_ONNX_MODEL=.temp/tflite_demo/encoder_0_simplified.onnx PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/examples/sample_conformer_encoder.py
NEURON_ONNX_MODEL=.temp/tflite_demo/encoder_0_simplified.onnx PYTHONPATH=src pytest -v --no-cov .agents/plugins/onnx-to-pytorch/examples/sample_conformer_encoder.py
```

| Verification Target | Cases | Cosine Similarity | Max Abs Diff | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `PositionalSinCosEmbedding` | 2 / 2 | `1.000000` | `5.960e-08` | Float32 sin/cos concat `[axis=2]`, zero `.tolist()` |
| `GatedUnitRelu` | 2 / 2 | `1.000000` | `0.000e+00` | `x * F.relu(gate)` |
| `TransformerBlock` (`layer_0..layer_5`) | 12 / 12 | `1.000000` | `1.43e-06 .. 6.68e-06` | Sweeps all 3 variants via `call_nodes`, strips `ff_mask_zero` |
| `ConformerEncoder` (unpadded `B=1, T=12`) | 1 / 1 | `1.000000` | `8.583e-06` | Full 6-layer end-to-end |
| `ConformerEncoder` (padded `B=2, T=16`) | 1 / 1 | `0.998561` | `3.927e-01` | 6 stacked `DynamicQuantizeMatMul` layers + `from_pretrained()` + `.to_float()` |
