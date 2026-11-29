"""Visualization, structural graph diff, and similarity analysis for neuron-toolkit."""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

from neuron_toolkit.viz.diff import GraphDiffResult, diff_functions, diff_graphs
from neuron_toolkit.viz.mermaid import (
    format_onnx_attributes,
    function_to_mermaid,
    inspect_functions_summary,
    node_window_to_mermaid,
    to_mermaid,
)
from neuron_toolkit.viz.similarity import (
    SimilarityCluster,
    SimilarityPair,
    compute_function_similarity,
    extract_wl_tokens,
    find_similar_top_level_nodes,
)

if TYPE_CHECKING:
    from neuron_toolkit.graph import NeuronGraph

__all__ = [
    "GraphDiffResult",
    "SimilarityCluster",
    "SimilarityPair",
    "compute_function_similarity",
    "diff_functions",
    "diff_graphs",
    "extract_wl_tokens",
    "find_similar_top_level_nodes",
    "format_onnx_attributes",
    "function_to_mermaid",
    "inspect_functions_summary",
    "node_window_to_mermaid",
    "to_html",
    "to_mermaid",
]


def to_html(graph: NeuronGraph, output_path: str | None = None) -> str:
    """Export graph as a standalone interactive HTML visualizer page."""
    mermaid_code = to_mermaid(graph)
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NeuronGraph Visualizer - {html.escape(getattr(graph, "name", "Model"))}</title>
    <script type="module">
        import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.esm.min.mjs';
        mermaid.initialize({{ startOnLoad: true, theme: 'neutral' }});
    </script>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            margin: 0;
            padding: 24px;
            background: #f8fafc;
            color: #1e293b;
        }}
        .header {{
            margin-bottom: 24px;
            padding-bottom: 12px;
            border-bottom: 1px solid #e2e8f0;
        }}
        .badge {{
            display: inline-block;
            background: #0284c7;
            color: white;
            padding: 4px 10px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 600;
        }}
        .canvas {{
            background: white;
            padding: 24px;
            border-radius: 12px;
            box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
            overflow: auto;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h2>NeuronGraph Topology</h2>
        <span class="badge">{len(graph.nodes)} Nodes</span>
        <span class="badge">{len(graph.inputs)} Inputs</span>
        <span class="badge">{len(graph.outputs)} Outputs</span>
    </div>
    <div class="canvas">
        <pre class="mermaid">
{mermaid_code}
        </pre>
    </div>
</body>
</html>
"""
    if output_path:
        from pathlib import Path

        Path(output_path).write_text(html_content, encoding="utf-8")

    return html_content
