# Guide: Model Visualization, Structural Diff & Similarity

`neuron-toolkit` provides native tools for inspecting model topologies through progressive Mermaid flowcharts, `FunctionProto` inventories, git-style structural graph diffs, Lite-ML Weisfeiler-Lehman similarity clustering, and standalone interactive HTML visualizers.

---

## 1. Terminal Text Summary

Print a structured ASCII representation of your graph directly in the console or Jupyter Notebook:

```python
from neuron_toolkit import NeuronGraph

graph = NeuronGraph.load("model.onnx")
print(graph)
```

---

## 2. Progressive Mermaid Flowchart Diagrams (`viz.mermaid`)

Export your top-level computation graph, a single custom `FunctionProto`, or a `k`-hop neighborhood around any node/tensor as a GitHub-flavored Mermaid flowchart:

```python
from neuron_toolkit.viz import (
    function_to_mermaid,
    inspect_functions_summary,
    node_window_to_mermaid,
    to_mermaid,
)

# 1. Top-level graph with attributes, shapes, and function markers:
mermaid_code = graph.to_mermaid(
    max_nodes=100,
    include_attrs=True,
    include_shapes=True,
    include_edge_labels=False,
    collapse_constants=True,
    mark_functions=True,
)

# 2. Inventory of all custom FunctionProtos (inner & expanded node counts):
for fn_info in graph.inspect_functions():
    print(fn_info["name"], fn_info["inner_nodes"], fn_info["expanded_nodes"], fn_info["call_count"])

# 3. Drill into one FunctionProto body or a k-hop window around a tensor/node:
print(graph.function_to_mermaid("TransformerBlock_Op_574a3978"))
print(node_window_to_mermaid(graph, center="/blocks.0/Add", hops=2))
```

---

## 3. Git-Style Structural Graph & Function Diff (`viz.diff`)

Compare two models or two `FunctionProto` variants (e.g., two Transformer block monomorphizations) with canonicalized unified diffs:

```python
from neuron_toolkit.viz import diff_functions, diff_graphs

# Diff two FunctionProtos inside the same model:
fn_diff = graph.diff_functions("TransformerBlock_a", "TransformerBlock_b")
print(fn_diff.unified_diff)
print(f"Similarity: {fn_diff.similarity:.3f}")

# Diff two ONNX graphs:
g_diff = diff_graphs("raw.onnx", "compiled.onnx")
print(g_diff.unified_diff)
```

---

## 4. Lite-ML Structural Similarity & Clustering (`viz.similarity`)

Group structurally similar `FunctionProto`s or top-level subgraphs using Weisfeiler-Lehman (`wl_depth=2`) neighborhood TF-IDF cosine + canonical op-sequence similarity:

```python
from neuron_toolkit.viz import compute_function_similarity, find_similar_top_level_nodes

sim = graph.similar_functions(similarity_threshold=0.70)
for cluster in sim["clusters"]:
    print(cluster.cluster_id, cluster.representative, cluster.members, cluster.avg_similarity)

top_groups = find_similar_top_level_nodes(graph, similarity_threshold=0.70)
```

You can also run this directly from the terminal via `neuron analyze model.onnx` and `neuron diff a.onnx b.onnx --git`.

---

## 5. Standalone Interactive HTML Visualizer

Generate an interactive HTML visualization page that can be opened in any web browser without needing Netron or any external installation:

```python
# Save interactive HTML page
graph.to_html("model_visualization.html")
```

The exported page includes:

- Total node, input, and output metric badges.
- Zoomable, pannable graph topology canvas powered by client-side Mermaid.js rendering.
- Zero local dependencies.
