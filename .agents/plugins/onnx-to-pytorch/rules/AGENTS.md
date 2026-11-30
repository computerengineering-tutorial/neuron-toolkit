# ONNX-to-PyTorch Reconstruction Harness Rules

When converting a simplified ONNX model into PyTorch modules:

1. **Progressive Disclosure First (Save Tokens)**:
   - Never dump an entire expanded ONNX graph at once.
   - Start with `overview` + `profile` + `quant-summary` + `probe-shapes`, then `inspect-clusters` + paginated `inspect-top` + `fn-bindings` + `scaffold --split`.
   - Use `--expand-subgraphs` for `If`/`Loop`/`Scan` models and `micro-resimplify` when encountering unfused glue patterns.

2. **Standalone 3-File Architecture & Strict Code Taste**:
   - Deliver `<model>.py` (pure PyTorch with `ModelConfig`, `from_pretrained()`, and `.to_float()`, zero imports of `onnx`/`onnxruntime`/`neuron_toolkit`), `<model>_onnx_loader.py` (`.safetensors` + `_config.json`), and `test_<model>_parity.py`.
   - Zero `.tolist()`, `.item()`, `.numpy()`, or unbuffered `torch.tensor(...)` inside `forward()`. Never hardcode `batch_size=1` when batch axes are dynamic.

3. **Active Memory, Retry Guard & Signed Audit Receipt Gate**:
   - Initialize the bottom-up dependency DAG (`memory_store.py init-dag <slug> <model.onnx>`) and query active + global pitfalls (`memory_query`) before implementing a block.
   - Record every non-obvious insight via `memory_note` and log verification failures before retrying (max 2 blind retries before mandatory `bisect` + `diff-onnx-vs-pt`).
   - Leaf blocks require `--snippet-file` + `--metrics` to become `verified`.
   - `<top_level>` CANNOT be marked `verified` without a matching SHA-256 `audit_receipt.json` emitted by `audit_reconstruction.py` (`onnx-auditor`), proving AST purity, cold-start `strict=True` reload, and multi-shape adversarial fuzzing.

4. **Do Not Use `uv` Unless Requested**:
   - Run verification scripts directly with `PYTHONPATH=src python3 ...` or `pytest --no-cov ...`.
