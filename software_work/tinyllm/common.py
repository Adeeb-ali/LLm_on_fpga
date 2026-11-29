"""Paths, model loading, progress logging."""
import json
import os
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]          # software_work/
MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
FP32_DIR = ROOT / "models" / "fp32"
REF_DIR = ROOT / "reference"
QUANT_DIR = ROOT / "quant"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
LOGS = ROOT / "logs"
EVAL_DIR = ROOT / "eval"

for d in (REF_DIR, QUANT_DIR, RESULTS, CACHE, LOGS):
    d.mkdir(parents=True, exist_ok=True)

N_THREADS = int(os.environ.get("TQ_THREADS", os.cpu_count() or 4))
torch.set_num_threads(N_THREADS)


def log_progress(step: str, status: str) -> None:
    """Append one row to logs/PROGRESS.md (a running log of every pipeline step)."""
    line = f"| {time.strftime('%H:%M')} | {step} | {status} |\n"
    with open(LOGS / "PROGRESS.md", "a") as f:
        f.write(line)
    print(line.strip(), flush=True)


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(FP32_DIR)


def load_fp32_model():
    """Load the pinned FP32 model and untie the output head from the embedding table.

    Untying keeps the math identical in FP32 but lets the head (a GEMV the FPGA streams)
    and the embedding table (a row lookup) be quantized separately, as on the hardware.
    """
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(FP32_DIR, torch_dtype=torch.float32)
    model.eval()
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(model.model.embed_tokens.weight.detach().clone())
        model.config.tie_word_embeddings = False
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def matrix_names(n_layers: int = 30):
    """The 211 weight matrices the FPGA streams, in stream order."""
    names = []
    for l in range(n_layers):
        for m in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            names.append(f"L{l:02d}.{m}")
    names.append("lm_head")
    return names


def get_linear(model, name):
    if name == "lm_head":
        return model.lm_head
    layer, m = name.split(".")
    l = int(layer[1:])
    blk = model.model.layers[l]
    if m in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return getattr(blk.self_attn, m)
    return getattr(blk.mlp, m)


def set_linear(model, name, module):
    if name == "lm_head":
        model.lm_head = module
        return
    layer, m = name.split(".")
    blk = model.model.layers[int(layer[1:])]
    parent = blk.self_attn if m in ("q_proj", "k_proj", "v_proj", "o_proj") else blk.mlp
    setattr(parent, m, module)
