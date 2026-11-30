---
name: onnx-to-pytorch
description: Progressive workflow for converting simplified ONNX models into pure standalone PyTorch modules (3-file decoupled output), weight loaders, and independently audited checkpoints using shape-annotated IR, live ORT probing, deterministic codegen, pytorch_blocks, and audit_reconstruction.
---

# ONNX-to-PyTorch Progressive Reconstruction Skill

## Workflow

### Phase 1: Triage, Live Shape Probe & Memory DAG
```bash
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py overview <model.onnx> --expand-subgraphs
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py profile <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py quant-summary <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py probe-shapes <model.onnx>
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py init-dag <slug> <model.onnx>
```

### Phase 2: Batch Clusters, Paginated Top-Level IR & 3-File Scaffold
- Batch-inspect similarity clusters & paginated top-level IR (`--stage 0` for `>150` nodes):
  ```bash
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py inspect-clusters <model.onnx>
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py inspect-top <model.onnx> --stage 0
  ```
- Generate the **3 decoupled standalone PyTorch files** (`<stem>.py`, `<stem>_onnx_loader.py`, `test_<stem>_parity.py`) with deterministic topological op lowering:
  ```bash
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py scaffold <model.onnx> --output <out_dir>/<stem>.py --split
  ```
- If an unfused pattern remains, tighten it cleanly with `micro-resimplify`:
  ```bash
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py micro-resimplify <model.onnx> --output <resimplified.onnx>
  ```

### Phase 3: Reuse `pytorch_blocks` & Semantic Extractors
Walk `memory_store.py next <slug>` bottom-up (parallel workers for `>= 4` leaf clusters):
1. Reuse `neuron_toolkit.eval.pytorch_blocks` (or inline via `export_standalone_blocks([...])` for standalone output):
   `RMSNorm`, `SkipLayerNorm`, `SkipRMSNorm`, `Linear`, `GatedUnit`, `FeedForward`, `FeedForwardSwiGLU`, `SplitQKV`, `MergeHeads`, `AxialRearrange`, `RotaryEmbedding`, `AttentionKeyPaddingMask`, `MultiFieldEmbedding`, `ResidualBlock`, `LogitsSoftCap`, `SoftmaxMatMul`, `ScaledDotProductAttention`, `MultiHeadAttention`, `GroupedQueryAttention`, `MultiHeadLatentAttention`, `DifferentialAttention`, `HighwayBlock`, `SqueezeExcitation`, `SpatialGatingUnit`, `ViTPatchEmbedding`, `ShiftedWindowAttention`, `MambaSSM`, `AudioLogMelCompressor`, `SequenceClassifierHead`, `MultiTaskDecoderHead`, `DeepMLPNormAct`.
2. Extract weights via `FunctionCallSite` (`extract_quantized_linears`, `extract_static_quantized_linears`, `extract_static_quantized_convs`, `extract_linears`, `extract_norms`, `extract_convs`, `extract_batchnorms`, `extract_groupnorms`, `extract_rotary_embeddings`, `detect_kv_cache_pairs`, `extract_control_flow_subgraphs`).
3. Consult model-family playbooks in `references/` when needed:
   - `references/tflite_quantized_conformer.md`
   - `references/audio_cnn_resnet_tcn.md`
   - `references/transformer_rope_kvcache.md`
   - `references/vision_and_multimodal.md`

### Phase 4: Structured Auto-Repair & Interactive Edge Debugging
When a block or full model diverges (max 2 blind retries before mandatory bisection):
- `shape_match=False` -> `probe-shapes <model.onnx>`
- `cos < 0.99` -> `bisect` + `diff-onnx-vs-pt <model.onnx> <py_file> --edge <e> --expr <...>` + `eval-edge <model.onnx> <e>`
- Verify block parity with `@test_from_onnx` and persist verified snippets via `memory_save_block`.

### Phase 5: Independent Zero-Trust Audit & Receipt Gate (`onnx-auditor`)
Export standalone checkpoint with `<stem>_onnx_loader.py` and run `audit_reconstruction.py`:
```bash
PYTHONPATH=src python3 <stem>_onnx_loader.py <model.onnx> --out-dir ckpt/
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/audit_reconstruction.py \
  <stem>.py --weights ckpt/<stem>.safetensors --config ckpt/<stem>_config.json \
  --simplified-onnx <model.onnx> --check-export \
  --receipt-out .neuron_memory/<slug>/audit_receipt.json
PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py save-block <slug> \
  --block "<top_level>" --status verified --snippet-file <stem>.py \
  --metrics '{"status":"audited"}' --receipt .neuron_memory/<slug>/audit_receipt.json
```

### CLI <-> MCP Tool Mapping
*(Prefer MCP tools when `onnx-to-pytorch-harness` is connected; otherwise use the CLI equivalents.)*

| Step | CLI (`onnx_harness.py` / `memory_store.py` / `audit_reconstruction.py`) | MCP Tool (`onnx-to-pytorch-harness`) |
| :--- | :--- | :--- |
| Triage & Shapes | `overview`, `profile`, `quant-summary`, `probe-shapes` | `onnx_overview`, `onnx_profile`, `onnx_quant_summary`, `onnx_probe_shapes` |
| Clusters & Diff | `inspect-clusters`, `inspect-func`, `fn-bindings` | `onnx_inspect_clusters`, `onnx_inspect_func`, `onnx_fn_bindings` |
| Top IR & Codegen | `inspect-top --stage 0`, `scaffold --split`, `micro-resimplify` | `onnx_inspect_top`, `onnx_scaffold`, `micro_resimplify_onnx` |
| Debug & Bisect | `bisect`, `eval-edge`, `diff-onnx-vs-pt` | `eval_onnx_edge`, `diff_onnx_vs_pytorch_edge` |
| Active Memory | `init-dag`, `next`, `status`, `query`, `note`, `save-block` | `memory_init_dag`, `memory_next`, `memory_status`, `memory_query`, `memory_note`, `memory_save_block` |
| Zero-Trust Audit | `audit_reconstruction.py ... --receipt-out ...` | `audit_pytorch_model` |
