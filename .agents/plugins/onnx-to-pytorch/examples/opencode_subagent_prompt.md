# Parameterized Subagent Prompt Template (`onnx-reconstructor`)

Use this template when delegating reconstruction of `<MODEL_PATH>` into `<OUTPUT_DIR>/<MODEL_SLUG>.py` (with memory slug `<MODEL_SLUG>`):

```text
You are reconstructing `<MODEL_PATH>` into a decoupled, standalone, Zero-Trust audited 3-file PyTorch project in `<OUTPUT_DIR>/` (`<MODEL_SLUG>.py`, `<MODEL_SLUG>_onnx_loader.py`, `test_<MODEL_SLUG>_parity.py`).

Strict Rules:
1. Do NOT use `uv`. Always run Python with `PYTHONPATH=src python3 ...` and tests with `PYTHONPATH=src pytest --no-cov ...`.
2. Start with progressive triage, live shape probing, and active memory DAG initialization:
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py overview <MODEL_PATH>` (add `--expand-subgraphs` if `If`/`Loop`/`Scan` is present)
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py profile <MODEL_PATH>`
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py quant-summary <MODEL_PATH>`
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py probe-shapes <MODEL_PATH>`
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py init-dag <MODEL_SLUG> <MODEL_PATH>`
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py query <MODEL_SLUG>`
3. Inspect clusters, paginated top-level IR, and generate the 3-file decoupled scaffold:
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py inspect-clusters <MODEL_PATH>`
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py inspect-top <MODEL_PATH> --stage 0`
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py fn-bindings <MODEL_PATH>`
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/onnx_harness.py scaffold <MODEL_PATH> --output <OUTPUT_DIR>/<MODEL_SLUG>.py --split`
   - If an isolated subgraph still has unfused glue patterns, run `onnx_harness.py micro-resimplify <MODEL_PATH> --rules ...` instead of hand-coding raw shape ops.
4. Work bottom-up (`memory_store.py next <MODEL_SLUG>`), inspecting ONLY the cluster representative + variant diffs (`--diff-against`), reusing `neuron_toolkit.eval.pytorch_blocks` (or `export_standalone_blocks`) and `FunctionCallSite` extractors (no hardcoded weight names).
   - Leaf blocks require `--snippet-file` and `--metrics` when marking `verified` in `memory_store.py`.
5. Follow strict Code Taste in `<MODEL_SLUG>.py`:
   - Pure `torch` + `torch.nn` ONLY (ZERO imports of `onnx`, `onnxruntime`, or `neuron_toolkit`).
   - Provide `ModelConfig`, `from_pretrained(cls, model_dir)`, and `.to_float()`.
   - ZERO `.tolist()`, `.item()`, `.numpy()`, `print()`, or unbuffered `torch.tensor(...)` inside `forward()`.
   - Support dynamic batch (`B > 1`) and strip TFLite lowering artifacts (e.g., `ff_mask_zero`) from public PyTorch signatures.
6. Verify blocks & full model via `test_<MODEL_SLUG>_parity.py` (`@test_from_onnx` + `OnnxVerificationSuite` + `strict=True` `.safetensors` reload) using tiered tolerances (Float32: `min_cosine=0.9999, atol=1e-4`; Single Quantized: `min_cosine=0.999, atol=1e-3`; Stacked Quantized: `min_cosine=0.998, atol=0.5, rtol=0.05`).
7. Structured Auto-Repair (Max 2 blind retries): if verification fails, log `memory_store.py note <MODEL_SLUG> --category failure ...` and run `bisect`, `eval-edge`, and `diff-onnx-vs-pt` before guessing.
8. Zero-Trust Auditor Gate: NEVER mark `<top_level>` as `verified` from self-written tests alone. First export checkpoint with `<OUTPUT_DIR>/<MODEL_SLUG>_onnx_loader.py`, then run:
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/audit_reconstruction.py <OUTPUT_DIR>/<MODEL_SLUG>.py --weights <OUTPUT_DIR>/ckpt/<MODEL_SLUG>.safetensors --config <OUTPUT_DIR>/ckpt/<MODEL_SLUG>_config.json --simplified-onnx <MODEL_PATH> --check-export --receipt-out .neuron_memory/<MODEL_SLUG>/audit_receipt.json`
   - `PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py save-block <MODEL_SLUG> --block "<top_level>" --status verified --snippet-file <OUTPUT_DIR>/<MODEL_SLUG>.py --metrics '{"status":"audited"}' --receipt .neuron_memory/<MODEL_SLUG>/audit_receipt.json`
```
