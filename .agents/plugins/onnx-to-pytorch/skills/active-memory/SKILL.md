---
name: active-memory
description: Active agent memory and note-taking protocol for recording ONNX-to-PyTorch leads, tensor conventions, weight mappings, verified code snippets, dependency DAGs, and failure root causes so agents never lose discoveries or repeat mistakes.
---

# Active Memory & Note System

Store and update persistent working memory under `.neuron_memory/<model_slug>/` (plus shared cross-model pitfalls under `.neuron_memory/_global/leads.json`):
- `notes.md` + `leads.json`: active leads, tensor semantics, dtype/quantization rules, shape invariants.
- `blocks.json` + `snippets/<block>.py`: bottom-up dependency DAG (`depends_on`), per-block status (`pending`, `in_progress`, `verified`, `failed`), weight map, and verified PyTorch snippet.
- `failures.md`: root-cause log of failed verification attempts.

## CLI / MCP Usage

- **Initialize DAG & check next unblocked blocks**:
  ```bash
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py init-dag <model_slug> <model.onnx>
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py next <model_slug>
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py status <model_slug>
  ```
- **Query model leads + global ONNX/PyTorch pitfalls**:
  ```bash
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py query <model_slug> --q "skiplayernorm"
  ```
- **Record a new lead (add `--global` for cross-model ONNX/PyTorch quirks)**:
  ```bash
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py note <model_slug> \
    --category lead --title "DynamicQuantizeMatMul layout" \
    --content "in_33 is uint8/int8 weight [K, N], in_34 is scale, in_7 is zero_point."
  ```
- **Save a verified block & snippet (snippet + metrics required for `verified`)**:
  ```bash
  PYTHONPATH=src python3 .agents/plugins/onnx-to-pytorch/scripts/memory_store.py save-block <model_slug> \
    --block TransformerBlock_Op_574a3978 --status verified --snippet-file path/to/block.py \
    --metrics '{"cosine_similarity": 0.99998, "max_abs_diff": 1.2e-5}'
  ```

## Mandatory Discipline
1. **Before coding a block**: run `init-dag` / `next` and `query` relevant keywords (auto-includes `_global` pitfalls).
2. **On any new insight**: immediately write a `lead` note.
3. **On verification failure**: immediately write a `failure` note with `max_abs_diff`, `cosine_similarity`, and diagnosed cause, and update the block with `--status failed`. After **2 failed attempts**, `blocks.json` sets `retry_limit_reached=True` — stop blind edits and run `bisect` + `eval-edge` + `diff-onnx-vs-pt`.
4. **On leaf verification pass**: save the clean `nn.Module` snippet and metrics via `save-block --status verified --snippet-file ... --metrics ...` (partial updates without `--metrics`/`--weight-map` preserve existing data).
5. **Top-level completion gate**: `<top_level>` CANNOT be marked `verified` without `--receipt .neuron_memory/<slug>/audit_receipt.json` from `audit_reconstruction.py` (`"passed": true`). Confirm `memory_store.py status <slug>` shows 0 `pending` and 0 `failed` blocks before finishing.
