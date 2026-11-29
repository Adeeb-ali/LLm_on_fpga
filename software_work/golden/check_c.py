"""Gate check: the C golden model must equal the Python golden model bit for bit.

Test A: 64 chat tokens, full logits at every position.
Test B: 1100 tokens (WikiText, crosses 1024 context) top-40 ids and logits at every position.
"""
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from golden.model import GoldenModel, topk
from golden import fixedpoint as fx
from tinyllm import data
from tinyllm.common import load_tokenizer, log_progress, save_json, RESULTS

HERE = Path(__file__).resolve().parent
BIN, EXE, TMP = HERE / "out" / "tinychat_INT8.bin", HERE / "c" / "golden", HERE / "out"
tok = load_tokenizer(); gm = GoldenModel()
res = {}
def run_c(ids, mode):
    np.asarray(ids, np.int32).tofile(TMP / "ids.bin")
    t0 = time.time(); subprocess.run([str(EXE), str(BIN), str(TMP / "ids.bin"), str(TMP / "c_out.bin"), mode], check=True)
    return np.fromfile(TMP / "c_out.bin", np.int32), time.time() - t0

ids = data.chat_test_set(tok)[3, :64]
py = gm.forward(ids, gm.new_cache()).numpy().astype(np.int32)
c, tc = run_c(ids, "full"); c = c.reshape(py.shape)
res["A_full_logits_64tok"] = {"equal": bool((py == c).all()), "n_diff": int((py != c).sum()), "c_seconds": tc}
print(res, flush=True)

ids = data.wikitext_test_ids(tok)[5000:6100]
pl = gm.forward(ids, gm.new_cache())
pi, pv = topk(pl, 40)
c, tc = run_c(ids, "top40"); c = c.reshape(len(ids), 40, 2)
eq_i, eq_v = (c[..., 0] == pi.numpy()), (c[..., 1] == pv.numpy())
res["B_top40_1100tok"] = {"equal": bool(eq_i.all() and eq_v.all()), "positions_differing": int((~(eq_i & eq_v)).any(-1).sum()),
                          "c_seconds": tc}
res["stats"] = dict(fx.STATS)
print(res, flush=True)
save_json(res, RESULTS / "golden" / "c_vs_python.json")
log_progress("G C golden", f"C vs Python bit-exact: A (64 tok full logits) {res['A_full_logits_64tok']['equal']}, "
             f"B (1100 tok top-40) {res['B_top40_1100tok']['equal']}")
