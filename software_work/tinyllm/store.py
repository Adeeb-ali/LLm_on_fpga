"""Load the chosen quantized weights (FP32/INT8/INT4 per matrix) into a fresh model."""
import torch

from .common import QUANT_DIR, load_fp32_model, matrix_names
from .quant import wrap_model


def load_quant_model(path=QUANT_DIR / "weights_candidates.pt"):
    snap = torch.load(path)
    model = load_fp32_model()
    names = matrix_names()
    q = wrap_model(model, names)
    for n, ql in q.items():
        ql.w32 = snap["w32"][n]
        ql.w8 = snap["w8"][n]
        ql.w4 = snap["w4"][n]
    for l, (a, b) in snap["norms"].items():
        model.model.layers[int(l)].input_layernorm.weight.data.copy_(a)
        model.model.layers[int(l)].post_attention_layernorm.weight.data.copy_(b)
    return model, q, snap
