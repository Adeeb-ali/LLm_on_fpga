"""Step 1: export SmolLM2-135M-Instruct from Hugging Face, pin the revision, write a manifest, sanity-check."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from huggingface_hub import HfApi, snapshot_download

from tinyllm.common import FP32_DIR, MODEL_ID, log_progress, save_json, load_fp32_model, load_tokenizer

info = HfApi().model_info(MODEL_ID)
rev = __import__("os").environ.get("TQ_REVISION") or info.sha   # TQ_REVISION pins the exact files (reference/model_manifest.json)
snapshot_download(MODEL_ID, revision=rev, local_dir=FP32_DIR,
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])

files = {}
for p in sorted(FP32_DIR.glob("*")):
    if p.is_file():
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()

model = load_fp32_model()
tok = load_tokenizer()
shapes = {n: list(t.shape) for n, t in model.state_dict().items()}
cfg = model.config
save_json({
    "model_id": MODEL_ID, "revision": rev, "files_sha256": files,
    "config": {k: getattr(cfg, k) for k in ("num_hidden_layers", "hidden_size", "num_attention_heads",
                                            "num_key_value_heads", "intermediate_size", "vocab_size",
                                            "rope_theta", "max_position_embeddings", "rms_norm_eps")
               if hasattr(cfg, k)},
    "n_params": sum(t.numel() for n, t in model.state_dict().items() if n != "lm_head.weight"),
    "tensor_shapes": shapes,
}, FP32_DIR / "model_manifest.json")

prompts = ["Hi, who are you?", "Write a C++ Hello World program.", "What is the capital of France?",
           "Give me three tips for staying focused while studying.", "Explain what an FPGA is in two sentences."]
out = []
for p in prompts:
    ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, return_tensors="pt")
    if not isinstance(ids, torch.Tensor):
        ids = ids["input_ids"]
    with torch.no_grad():
        g = model.generate(ids, max_new_tokens=96, do_sample=False)
    ans = tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)
    out.append({"prompt": p, "answer": ans})
    print(f"\n### {p}\n{ans}")
save_json(out, FP32_DIR.parent.parent / "results" / "sanity_fp32.json")
log_progress("S1 Export", f"SmolLM2-135M-Instruct exported, revision {rev[:10]}, 5 sanity prompts answered")
