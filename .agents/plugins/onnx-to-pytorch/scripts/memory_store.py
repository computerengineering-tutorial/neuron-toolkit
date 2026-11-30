"""Active memory and note-taking store for ONNX-to-PyTorch reconstruction agents."""

from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import json
import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


_GLOBAL_PITFALLS: list[dict[str, Any]] = [
    {
        "id": 1,
        "category": "convention",
        "title": "SkipLayerNormalization / SkipSimplifiedLayerNormalization output[3] residual",
        "content": "Output[0] is normalized; output[3] is unnormalized input_skip_bias_sum (x + skip + bias). Composite TransformerBlocks often wire output[3] as the FFN skip residual!",
        "tags": ["skiplayernorm", "skiprmsnorm", "residual", "norm"],
    },
    {
        "id": 2,
        "category": "convention",
        "title": "DynamicQuantizeMatMul bias placement variants",
        "content": "Bias may appear as the 5th input of DynamicQuantizeMatMul (e.g. Attention) OR as a trailing Add node (e.g. FFN). FunctionCallSite.extract_quantized_linears() handles both.",
        "tags": ["dynamicquantizematmul", "quantize", "bias"],
    },
    {
        "id": 3,
        "category": "convention",
        "title": "BiasGelu fused linear bias",
        "content": "When Linear is followed by com.microsoft::BiasGelu, total bias is b_linear + b_biasgelu. FunctionCallSite.extract_linears() merges both automatically.",
        "tags": ["biasgelu", "linear", "gelu"],
    },
    {
        "id": 4,
        "category": "convention",
        "title": "RotaryEmbedding interleaved vs half-split layout",
        "content": "Check interleaved attribute (1=adjacent pairs via Reshape(...,2)->Split; 0=split halves). Use neuron_toolkit.eval.pytorch_blocks.RotaryEmbedding.from_call_site().",
        "tags": ["rope", "rotaryembedding", "interleaved"],
    },
    {
        "id": 5,
        "category": "convention",
        "title": "ONNX Reshape allowzero=0 and TFLite time-major [T, B, D]",
        "content": "ONNX Reshape(..., [0, ...]) with allowzero=0 preserves the input dimension size at that index. TFLite-converted Conformers often transpose [B, T, D] <-> [T, B, D] at model boundaries.",
        "tags": ["reshape", "allowzero", "tflite", "layout", "transpose"],
    },
]


class ActiveMemoryStore:
    """Persistent structured + markdown memory store under ``.neuron_memory/<model_slug>``."""

    def __init__(self, model_slug: str, root_dir: str | Path = ".neuron_memory") -> None:
        safe_slug = "".join(c if c.isalnum() or c in "-_." else "_" for c in model_slug)
        self.root_dir = Path(root_dir)
        self.root = self.root_dir / safe_slug
        self.global_dir = self.root_dir / "_global"
        self.global_leads_path = self.global_dir / "leads.json"
        self.snippets_dir = self.root / "snippets"
        self.leads_path = self.root / "leads.json"
        self.blocks_path = self.root / "blocks.json"
        self.notes_md_path = self.root / "notes.md"
        self.failures_md_path = self.root / "failures.md"
        self.lock_path = self.root / ".lock"

    def _ensure_dirs(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.snippets_dir.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self._ensure_dirs()
        with self.lock_path.open("a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_json_atomic(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=2, sort_keys=False)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            Path(tmp_name).replace(path)
        except Exception:
            with contextlib.suppress(OSError):
                Path(tmp_name).unlink()
            raise

    def ensure_global_pitfalls(self) -> list[dict[str, Any]]:
        """Seed or load cross-model ONNX/PyTorch pitfalls in ``.neuron_memory/_global/leads.json``."""
        if self.global_leads_path.exists():
            return self._read_json(self.global_leads_path, [])
        now = _utc_now()
        seeded = [{**item, "created_at": now, "updated_at": now, "scope": "global"} for item in _GLOBAL_PITFALLS]
        self._write_json_atomic(self.global_leads_path, seeded)
        return seeded

    def add_or_update_note(
        self,
        *,
        category: str,
        title: str,
        content: str,
        tags: list[str] | None = None,
        global_scope: bool = False,
    ) -> dict[str, Any]:
        """Upsert a lead/note by (category, title) and rebuild markdown view."""
        with self._locked():
            target_path = self.global_leads_path if global_scope else self.leads_path
            leads: list[dict[str, Any]] = self.ensure_global_pitfalls() if global_scope else self._read_json(target_path, [])
            now = _utc_now()
            entry: dict[str, Any] | None = next(
                (x for x in leads if x.get("title") == title and x.get("category") == category),
                None,
            )
            if entry is not None:
                entry["content"] = content
                entry["tags"] = sorted(set(entry.get("tags", [])) | set(tags or []))
                entry["updated_at"] = now
                action = "updated"
            else:
                next_id = max((int(x.get("id", 0)) for x in leads), default=0) + 1
                entry = {
                    "id": next_id,
                    "category": category,
                    "title": title,
                    "content": content,
                    "tags": sorted(set(tags or [])),
                    "created_at": now,
                    "updated_at": now,
                }
                if global_scope:
                    entry["scope"] = "global"
                leads.append(entry)
                action = "created"

            self._write_json_atomic(target_path, leads)
            if not global_scope:
                self._sync_markdown_views(leads)
            return {"action": action, "entry": entry}

    def _sync_markdown_views(self, leads: list[dict[str, Any]]) -> None:
        self._ensure_dirs()
        note_lines = ["# Active Agent Leads & Notes\n"]
        fail_lines = ["# Verification Failure Log\n"]
        for item in leads:
            tag_str = f" `[{', '.join(item.get('tags', []))}]`" if item.get("tags") else ""
            block = (
                f"## [{item['category']}] {item['title']}{tag_str}\n"
                f"_Updated: {item['updated_at']}_\n\n"
                f"{item['content']}\n\n"
            )
            if item["category"] == "failure":
                fail_lines.append(block)
            else:
                note_lines.append(block)
        self.notes_md_path.write_text("".join(note_lines), encoding="utf-8")
        self.failures_md_path.write_text("".join(fail_lines), encoding="utf-8")

    @staticmethod
    def _validate_audit_receipt(receipt_path: Path) -> dict[str, Any]:
        """Validate existence, ``passed=True``, and live file SHA-256 digests of ``audit_receipt.json``."""
        import hashlib

        if not receipt_path.exists():
            msg = f"Cannot mark <top_level> 'verified' without valid audit_receipt.json (missing: {receipt_path}). Run audit_reconstruction.py first."
            raise ValueError(msg)
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        if not data.get("passed"):
            msg = f"Audit receipt {receipt_path} recorded passed=False; cannot mark <top_level> 'verified'."
            raise ValueError(msg)
        files = data.get("files", {})
        if not files or "model_py" not in files or "weights" not in files or "simplified_onnx" not in files:
            msg = f"Audit receipt {receipt_path} is missing required SHA-256 file entries."
            raise ValueError(msg)
        for key, meta in files.items():
            fpath = Path(meta.get("path", ""))
            expected_sha = meta.get("sha256", "")
            if not fpath.exists():
                msg = f"Audit receipt file {key!r} no longer exists on disk: {fpath}"
                raise ValueError(msg)
            h = hashlib.sha256()
            with fpath.open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    h.update(chunk)
            actual_sha = h.hexdigest()
            if actual_sha != expected_sha:
                msg = f"Audit receipt SHA-256 mismatch for {key!r} ({fpath}): file was modified after audit."
                raise ValueError(msg)
        return data

    def save_block(
        self,
        *,
        block_name: str,
        status: str,
        code_snippet: str = "",
        weight_map: dict[str, str] | None = None,
        metrics: dict[str, Any] | None = None,
        notes: str = "",
        depends_on: list[str] | None = None,
        receipt_path: str | Path | None = None,
        allow_empty: bool = False,
    ) -> dict[str, Any]:
        """Record or update a block's status, verified snippet, weight map, and verification metrics."""
        with self._locked():
            blocks: dict[str, Any] = self._read_json(self.blocks_path, {})
            prev = blocks.get(block_name, {})
            now = _utc_now()
            safe_block = "".join(c if c.isalnum() or c in "-_." else "_" for c in block_name)
            snippet_rel = ""
            if code_snippet.strip():
                self._ensure_dirs()
                snippet_path = self.snippets_dir / f"{safe_block}.py"
                snippet_path.write_text(code_snippet, encoding="utf-8")
                snippet_rel = str(snippet_path)

            eff_snippet = snippet_rel or prev.get("snippet_path", "")
            eff_metrics = metrics if metrics is not None else prev.get("metrics", {})
            eff_wmap = weight_map if weight_map is not None else prev.get("weight_map", {})
            eff_attempts = int(prev.get("attempt_count", 0)) + (1 if status == "failed" else 0)

            eff_receipt_str = str(receipt_path) if receipt_path else prev.get("receipt_path", "")
            if status == "verified" and not allow_empty:
                if not eff_snippet:
                    msg = f"Cannot mark block {block_name!r} as 'verified' without code_snippet or existing snippet_path (pass allow_empty=True to override)."
                    raise ValueError(msg)
                if not eff_metrics:
                    msg = f"Cannot mark block {block_name!r} as 'verified' without verification metrics (pass allow_empty=True to override)."
                    raise ValueError(msg)
                if block_name == "<top_level>":
                    r_p = Path(eff_receipt_str) if eff_receipt_str else (self.root / "audit_receipt.json")
                    receipt_data = self._validate_audit_receipt(r_p)
                    eff_receipt_str = str(r_p)
                    eff_metrics = {
                        **eff_metrics,
                        "audit_tier": receipt_data.get("tier", {}).get("tier_name", ""),
                        "audit_worst_cosine": receipt_data.get("worst_min_cosine"),
                        "audit_worst_rel_l2": receipt_data.get("worst_rel_l2"),
                        "audit_fuzz": f"{receipt_data.get('fuzz_passed')}/{receipt_data.get('fuzz_total')}",
                    }

            record = {
                "block_name": block_name,
                "status": status,
                "snippet_path": eff_snippet,
                "weight_map": eff_wmap,
                "metrics": eff_metrics,
                "notes": notes or prev.get("notes", ""),
                "depends_on": depends_on if depends_on is not None else prev.get("depends_on", []),
                "attempt_count": eff_attempts,
                "retry_limit_reached": eff_attempts >= 2,
                "receipt_path": eff_receipt_str,
                "updated_at": now,
            }
            blocks[block_name] = record
            self._write_json_atomic(self.blocks_path, blocks)
            return record

    def init_dag_from_model(self, model_path: str | Path) -> dict[str, Any]:
        """Populate ``blocks.json`` with bottom-up cluster dependencies and ``<top_level>``."""
        from neuron_toolkit.graph import NeuronGraph
        from neuron_toolkit.viz import compute_function_similarity

        self.ensure_global_pitfalls()
        graph = NeuronGraph.load(str(model_path), load_external_data=False)
        sim = compute_function_similarity(graph, similarity_threshold=0.70)
        fn_to_rep: dict[str, str] = {}
        for cl in sim["clusters"]:
            for m in cl.members:
                fn_to_rep[m] = cl.representative

        fn_objs = graph.functions
        reachable_fns: set[str] = set()
        queue = [c.op_type for c in graph.call_sites(include_nested=False)]
        while queue:
            cur_fn = queue.pop()
            if cur_fn in reachable_fns:
                continue
            reachable_fns.add(cur_fn)
            if cur_fn in fn_objs:
                for nested in fn_objs[cur_fn].nested_functions():
                    if nested.name not in reachable_fns:
                        queue.append(nested.name)

        created: list[str] = []
        with self._locked():
            blocks: dict[str, Any] = self._read_json(self.blocks_path, {})
            now = _utc_now()
            for cl in sim["clusters"]:
                if not any(m in reachable_fns for m in cl.members):
                    continue
                rep = cl.representative
                deps: list[str] = []
                if rep in fn_objs:
                    for nested in fn_objs[rep].nested_functions():
                        child_rep = fn_to_rep.get(nested.name, nested.name)
                        if child_rep != rep and child_rep not in deps:
                            deps.append(child_rep)
                if rep not in blocks:
                    blocks[rep] = {
                        "block_name": rep,
                        "status": "pending",
                        "snippet_path": "",
                        "weight_map": {},
                        "metrics": {},
                        "notes": f"Cluster members={cl.members}",
                        "depends_on": deps,
                        "updated_at": now,
                    }
                    created.append(rep)
                elif not blocks[rep].get("depends_on"):
                    blocks[rep]["depends_on"] = deps

            top_deps = sorted({fn_to_rep.get(c.op_type, c.op_type) for c in graph.call_sites(include_nested=False)})
            if "<top_level>" not in blocks:
                blocks["<top_level>"] = {
                    "block_name": "<top_level>",
                    "status": "pending",
                    "snippet_path": "",
                    "weight_map": {},
                    "metrics": {},
                    "notes": "Full model assembly and end-to-end verification",
                    "depends_on": top_deps,
                    "updated_at": now,
                }
                created.append("<top_level>")
            self._write_json_atomic(self.blocks_path, blocks)
        return {"created": created, "total_blocks": len(blocks), "blocks": blocks}

    def next_unblocked_blocks(self) -> list[dict[str, Any]]:
        """Return non-verified blocks whose ``depends_on`` entries are all ``verified``."""
        blocks: dict[str, Any] = self._read_json(self.blocks_path, {})
        verified = {name for name, rec in blocks.items() if rec.get("status") == "verified"}
        ready: list[dict[str, Any]] = []
        for rec in blocks.values():
            if rec.get("status") == "verified":
                continue
            deps = rec.get("depends_on", [])
            if all(d in verified for d in deps):
                ready.append(rec)
        # Prefer leaf blocks (fewer dependencies) before <top_level>
        ready.sort(key=lambda r: (r["block_name"] == "<top_level>", len(r.get("depends_on", [])), r["block_name"]))
        return ready

    def query(
        self,
        query_text: str = "",
        *,
        category: str | None = None,
        include_global: bool = True,
    ) -> dict[str, Any]:
        """Search model leads, global ONNX pitfalls, and tracked blocks."""
        leads: list[dict[str, Any]] = self._read_json(self.leads_path, [])
        global_leads: list[dict[str, Any]] = self.ensure_global_pitfalls() if include_global else []
        blocks: dict[str, Any] = self._read_json(self.blocks_path, {})
        q = query_text.strip().lower()

        matched_leads = []
        for item in leads + global_leads:
            if category and item.get("category") != category:
                continue
            hay = f"{item.get('title', '')} {item.get('content', '')} {' '.join(item.get('tags', []))}".lower()
            if not q or q in hay:
                matched_leads.append(item)

        matched_blocks = {}
        for name, blk in blocks.items():
            hay = f"{name} {blk.get('status', '')} {blk.get('notes', '')}".lower()
            if not q or q in hay:
                matched_blocks[name] = blk

        return {"leads": matched_leads, "blocks": matched_blocks}

    def status_summary(self) -> str:
        """Return a concise token-efficient status summary of active memory."""
        leads: list[dict[str, Any]] = self._read_json(self.leads_path, [])
        blocks: dict[str, Any] = self._read_json(self.blocks_path, {})

        status_counts: dict[str, int] = {}
        for blk in blocks.values():
            st = blk.get("status", "unknown")
            status_counts[st] = status_counts.get(st, 0) + 1

        lines = [
            f"=== Active Memory ({self.root}) ===",
            f"Leads/Notes: {len(leads)} | Tracked Blocks: {len(blocks)} {status_counts}",
        ]
        if blocks:
            lines.append("Blocks:")
            for name, blk in sorted(blocks.items()):
                m = blk.get("metrics", {})
                cos = m.get("cosine_similarity", m.get("min_cosine", m.get("cosine", "")))
                cos_str = f" cos={cos}" if cos != "" else ""
                deps = blk.get("depends_on", [])
                dep_str = f" deps={deps}" if deps else ""
                lines.append(f"  - [{blk.get('status')}] {name}{cos_str}{dep_str}")
        if leads:
            lines.append("Recent Leads:")
            for item in leads[-8:]:
                preview = item["content"].replace("\n", " ")[:90]
                lines.append(f"  * [{item['category']}] {item['title']}: {preview}")
        return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Active memory store CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stat = sub.add_parser("status")
    p_stat.add_argument("model_slug")

    p_q = sub.add_parser("query")
    p_q.add_argument("model_slug")
    p_q.add_argument("--q", default="")
    p_q.add_argument("--category", default=None)
    p_q.add_argument("--no-global", action="store_true")

    p_note = sub.add_parser("note")
    p_note.add_argument("model_slug")
    p_note.add_argument("--category", default="lead")
    p_note.add_argument("--title", "--key", dest="title", required=True)
    p_note.add_argument("--content", "--note", dest="content", required=True)
    p_note.add_argument("--tags", nargs="*", default=[])
    p_note.add_argument("--global", dest="is_global", action="store_true")

    p_blk = sub.add_parser("save-block")
    p_blk.add_argument("model_slug")
    p_blk.add_argument("--block", required=True)
    p_blk.add_argument("--status", required=True, choices=["pending", "in_progress", "verified", "failed"])
    p_blk.add_argument("--snippet-file", default=None)
    p_blk.add_argument("--metrics", default=None)
    p_blk.add_argument("--weight-map", default=None)
    p_blk.add_argument("--notes", default="")
    p_blk.add_argument("--receipt", default=None)
    p_blk.add_argument("--allow-empty", action="store_true")

    p_dag = sub.add_parser("init-dag")
    p_dag.add_argument("model_slug")
    p_dag.add_argument("model_path")

    p_nxt = sub.add_parser("next")
    p_nxt.add_argument("model_slug")

    args = parser.parse_args()
    store = ActiveMemoryStore(args.model_slug)

    if args.cmd == "status":
        print(store.status_summary())
    elif args.cmd == "query":
        print(json.dumps(store.query(args.q, category=args.category, include_global=not args.no_global), indent=2))
    elif args.cmd == "note":
        res = store.add_or_update_note(
            category=args.category, title=args.title, content=args.content, tags=args.tags, global_scope=args.is_global
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "save-block":
        code = Path(args.snippet_file).read_text(encoding="utf-8") if args.snippet_file else ""
        res = store.save_block(
            block_name=args.block,
            status=args.status,
            code_snippet=code,
            weight_map=json.loads(args.weight_map) if args.weight_map else None,
            metrics=json.loads(args.metrics) if args.metrics else None,
            notes=args.notes,
            receipt_path=args.receipt,
            allow_empty=args.allow_empty,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "init-dag":
        print(json.dumps(store.init_dag_from_model(args.model_path), indent=2))
    elif args.cmd == "next":
        print(json.dumps(store.next_unblocked_blocks(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
