"""INT4 GEMV vectors from the M0 export (so the HLS engine is also verified on 4-bit matrices).
Writes golden/out/tinychat_M0.bin and golden/vectors/gemv_int4/<case>/ (same file layout as gemv/)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from golden import fixedpoint as fx
from golden.model import GoldenModel
from golden.weight_writer import write_image
from tinyllm.common import QUANT_DIR, matrix_names
HERE = Path(__file__).resolve().parent
gm = GoldenModel(QUANT_DIR / "final_M0" / "weights_final.pt")
print(write_image(gm, HERE / "out" / "tinychat_M0.bin"))
names = matrix_names()
int4 = [n for n in names if gm.mats[n].bits == 4]
pick = {}
for n in int4:
    W = gm.mats[n]; pick.setdefault((W.O, W.N), n)
torch.manual_seed(3)
man = []
for (O, N), n in pick.items():
    W = gm.mats[n]
    x = (torch.randn(1, N) * 2 ** 15).to(fx.I64)
    xc, xm, xe = fx.act_quant(x, 32)
    y = fx.gemv(xc, xm, xe, W)
    assert (y == fx.gemv_int(xc, xm, xe, W)).all()
    case = f"{n.split('.')[-1]}_{O}x{N}_int4"
    d = HERE / "vectors" / "gemv_int4" / case; d.mkdir(parents=True, exist_ok=True)
    xc[0].numpy().astype(np.int8).tofile(d / "x_codes.bin"); xm[0].numpy().astype(np.int32).tofile(d / "x_m.bin")
    xe[0].numpy().astype(np.int32).tofile(d / "x_e.bin"); y[0].numpy().astype(np.int32).tofile(d / "y.bin")
    man.append({"case": case, "matrix": n, "matrix_index": names.index(n), "rows": O, "cols": N, "bits": 4})
(HERE / "vectors" / "gemv_int4" / "cases.json").write_text(json.dumps(man, indent=1))
print(man)
