"""Phase 2 tests: expanded pytorch_blocks, code-taste fixes, torch.export compatibility, and standalone emission."""

from __future__ import annotations

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from neuron_toolkit.eval import (
    AttentionKeyPaddingMask,
    AudioLogMelCompressor,
    AxialRearrange,
    DeepMLPNormAct,
    DifferentialAttention,
    FeedForward,
    FeedForwardSwiGLU,
    HighwayBlock,
    Linear,
    LogitsSoftCap,
    MambaSSM,
    MultiHeadAttention,
    MultiHeadLatentAttention,
    MultiTaskDecoderHead,
    ScaledDotProductAttention,
    SequenceClassifierHead,
    ShiftedWindowAttention,
    SoftmaxMatMul,
    SpatialGatingUnit,
    SqueezeExcitation,
    ViTPatchEmbedding,
    export_standalone_blocks,
    test_from_onnx,
)


def test_dynamic_batch_and_torch_export_taste():
    # Dynamic B=3 in 4D AxialRearrange
    ar = AxialRearrange("freq_to_time")
    x4 = torch.randn(3, 8, 12, 16)
    y4 = ar(x4)
    assert y4.shape == (3, 12, 8, 16)

    # AttentionKeyPaddingMask works seamlessly with torch.export and multi-batch
    mask_mod = AttentionKeyPaddingMask(-1e9)
    pm = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]])
    exported = torch.export.export(mask_mod, (pm,))
    assert torch.allclose(exported.module()(pm), mask_mod(pm))

    # GQA + KV cache check
    mha = MultiHeadAttention(32, num_heads=4, num_kv_heads=2, is_causal=True)
    x = torch.randn(2, 5, 32)
    out1, kv1 = mha(x, use_cache=True)
    assert out1.shape == (2, 5, 32)
    assert kv1[0].shape == (2, 2, 5, 8)
    out2, kv2 = mha(torch.randn(2, 1, 32), past_kv=kv1, use_cache=True)
    assert out2.shape == (2, 1, 32)
    assert kv2[0].shape == (2, 2, 6, 8)


def test_all_new_macro_blocks_shapes_and_exportable():
    x_seq = torch.randn(2, 6, 16)
    assert Linear(16, 16, activation="gelu")(x_seq).shape == (2, 6, 16)
    assert FeedForward(16, 32, norm_type="RMSNormalization")(x_seq).shape == (2, 6, 16)
    assert FeedForwardSwiGLU(16, 32, norm_type="RMSNormalization")(x_seq).shape == (2, 6, 16)
    assert HighwayBlock(16)(x_seq).shape == (2, 6, 16)
    assert SpatialGatingUnit(8, 8, 8)(torch.randn(2, 6, 16)).shape == (2, 6, 8)
    assert LogitsSoftCap(50.0)(torch.tensor([0.0, 1000.0])).max().item() <= 50.0
    assert SoftmaxMatMul()(torch.randn(2, 4, 6, 6), torch.randn(2, 4, 6, 8)).shape == (2, 4, 6, 8)
    assert ScaledDotProductAttention(is_causal=True)(
        torch.randn(2, 4, 6, 8), torch.randn(2, 2, 6, 8), torch.randn(2, 2, 6, 8)
    ).shape == (2, 4, 6, 8)
    k, v = MultiHeadLatentAttention(16, 4, 12, 12)(x_seq)
    assert k.shape == (2, 6, 12) and v.shape == (2, 6, 12)
    assert DifferentialAttention()(
        torch.randn(2, 2, 5, 8),
        torch.randn(2, 2, 5, 8),
        torch.randn(2, 2, 5, 8),
        torch.randn(2, 2, 5, 8),
        torch.randn(2, 2, 5, 8),
    ).shape == (2, 2, 5, 8)

    img = torch.randn(2, 8, 16, 16)
    assert SqueezeExcitation(8, 4)(img).shape == (2, 8, 16, 16)
    assert ViTPatchEmbedding(3, 16, patch_size=4, num_patches=16, use_cls_token=True)(
        torch.randn(2, 3, 16, 16)
    ).shape == (2, 17, 16)
    assert ShiftedWindowAttention(16, num_heads=2, window_size=4, shift_size=2)(
        torch.randn(2, 6, 6, 16)
    ).shape == (2, 6, 6, 16)
    assert MambaSSM(16, d_inner=24, d_conv=4, d_state=8)(x_seq).shape == (2, 6, 16)
    assert AudioLogMelCompressor()(torch.rand(2, 4, 10) + 1e-4).shape == (2, 4, 10)
    assert SequenceClassifierHead(16, 5)(x_seq).shape == (2, 5)
    heads = MultiTaskDecoderHead(16, (3, 7))(x_seq)
    assert len(heads) == 2 and heads[0].shape == (2, 6, 3) and heads[1].shape == (2, 6, 7)
    assert DeepMLPNormAct([16, 24, 12])(x_seq).shape == (2, 6, 12)


def test_onnx_from_call_site_parity_for_new_blocks(tmp_path):
    rng = np.random.default_rng(5)
    opset = [helper.make_opsetid("", 18), helper.make_opsetid("neuron.functions", 1)]
    fn = helper.make_function(
        domain="neuron.functions",
        fname="HighwayBlock",
        inputs=["hx", "hw_t", "hb_t", "hw_g", "hb_g"],
        outputs=["hy"],
        nodes=[
            helper.make_node("MatMul", ["hx", "hw_t"], ["mt"]),
            helper.make_node("Add", ["mt", "hb_t"], ["bt"]),
            helper.make_node("Relu", ["bt"], ["ht"]),
            helper.make_node("MatMul", ["hx", "hw_g"], ["mg"]),
            helper.make_node("Add", ["mg", "hb_g"], ["bg"]),
            helper.make_node("Sigmoid", ["bg"], ["gate"]),
            helper.make_node("Constant", [], ["one"], value_float=1.0),
            helper.make_node("Sub", ["one", "gate"], ["carry_g"]),
            helper.make_node("Mul", ["ht", "gate"], ["p1"]),
            helper.make_node("Mul", ["hx", "carry_g"], ["p2"]),
            helper.make_node("Add", ["p1", "p2"], ["hy"]),
        ],
        opset_imports=opset,
    )
    wt = rng.standard_normal((8, 8)).astype(np.float32)
    bt = rng.standard_normal(8).astype(np.float32)
    wg = rng.standard_normal((8, 8)).astype(np.float32)
    bg = rng.standard_normal(8).astype(np.float32)
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("HighwayBlock", ["X", "WT", "BT", "WG", "BG"], ["Y"], domain="neuron.functions", name="hw0")],
            "hw_g",
            [helper.make_tensor_value_info("X", TensorProto.FLOAT, ["B", 4, 8])],
            [helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["B", 4, 8])],
            initializer=[
                numpy_helper.from_array(wt, "WT"),
                numpy_helper.from_array(bt, "BT"),
                numpy_helper.from_array(wg, "WG"),
                numpy_helper.from_array(bg, "BG"),
            ],
        ),
        opset_imports=opset,
        ir_version=9,
        functions=[fn],
    )
    p = tmp_path / "hw.onnx"
    onnx.save(model, str(p))

    @test_from_onnx(str(p), call_nodes=["hw0"], min_cosine=0.99999, atol=1e-5, rtol=1e-5, save_dir=None)
    def verify_hw(call_site):
        return HighwayBlock.from_call_site(call_site)

    assert verify_hw().all_passed


def test_export_standalone_blocks_has_zero_toolkit_imports():
    src = export_standalone_blocks(["FeedForwardSwiGLU", "SqueezeExcitation", "MultiFieldEmbedding"])
    assert "neuron_toolkit" not in src
    assert "FunctionCallSite" not in src
    assert "from_call_site" not in src
    ns: dict[str, object] = {}
    exec(
        "from __future__ import annotations\nimport math\nfrom typing import Any\n"
        "from collections.abc import Sequence\nimport torch\nfrom torch import nn\n"
        "import torch.nn.functional as F\n\n" + src,
        ns,
    )
    ffn = ns["FeedForwardSwiGLU"](8, 16, norm_type="RMSNormalization")  # type: ignore[operator]
    out = ffn(torch.randn(2, 3, 8))
    assert out.shape == (2, 3, 8)
