"""Charts in evidence/screenshots/ from the board logs and quantization results.

    quantization/env/venv/bin/python evidence/make_charts.py
"""
import json, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = "evidence/screenshots/"
BLUE, ORANGE, TXT, TXT2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TXT2, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlecolor": TXT, "axes.titlesize": 13, "axes.titleweight": "bold", "savefig.dpi": 150})

def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8); ax.set_axisbelow(True)

log2 = open("evidence/board/test_v2_2_board.log").read()
log1 = open("evidence/board/test_v1_board.log").read()
v22 = float(re.search(r"BIT-EXACT.*?([\d.]+) tok/s", log2).group(1))
v1 = float(re.search(r"new tok at ([\d.]+) tok/s", log1).group(1))
arm = float(re.search(r"ARM only.*?\(([\d.]+) tok/s", log1).group(1))

fig, ax = plt.subplots(figsize=(8, 3.2))
names = ["ARM only (no FPGA)", "v1: GEMV on FPGA", "v2.2: whole token on FPGA"]
vals = [arm, v1, v22]
ax.barh(names[::-1], vals[::-1], color=BLUE, height=0.55)
for y, v in enumerate(vals[::-1]):
    ax.text(v + 0.2, y, f"{v:.2f} tok/s", va="center", color=TXT)
ax.set_xlim(0, 15); ax.set_xlabel("tokens / s"); grid(ax, "x")
ax.set_title("Decode speed on the PYNQ-Z2 (board logs)", loc="left")
fig.tight_layout(); fig.savefig(out + "05_speed_v1_vs_v2.png"); plt.close(fig)

ctx = [(int(a), float(b)) for a, b in re.findall(r"context\s+(\d+): [\d.]+ ms/token = ([\d.]+) tok/s", log2)]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot([c for c, _ in ctx], [t for _, t in ctx], color=BLUE, lw=2, marker="o", ms=8)
for c, t in ctx:
    ax.annotate(f"{t:.2f}", (c, t), textcoords="offset points", xytext=(0, 10), ha="center", color=TXT)
ax.set_ylim(0, 15); ax.set_xlabel("context length (tokens)"); ax.set_ylabel("tokens / s"); grid(ax)
ax.set_title("v2.2 speed vs context length", loc="left")
fig.tight_layout(); fig.savefig(out + "06_speed_vs_context_v2.png"); plt.close(fig)

def layers(p):
    r = []
    for l in open(p):
        m = re.match(r"layer\s+(\d+): (?:all \d+ positions exact|(\d+) positions differ)", l)
        if m: r.append(int(m.group(2) or 0))
    return r
b, g = layers("evidence/board/layer_check_v2_1_broken_61pos.txt"), layers("evidence/board/layer_check_v2_2_61pos.txt")
fig, ax = plt.subplots(figsize=(9, 3.6))
L = range(len(b))
ax.plot(L, b, color=ORANGE, lw=2, marker="o", ms=6, label="v2.1 (broken DSP cascades)")
ax.plot(L, g, color=BLUE, lw=2, marker="o", ms=6, label="v2.2")
ax.set_xlabel("layer"); ax.set_ylabel("positions with KV mismatch (of 61)"); ax.set_ylim(-3, 66); grid(ax)
ax.legend(frameon=False, loc="center right")
ax.set_title("Board KV cache vs C model, per layer", loc="left")
fig.tight_layout(); fig.savefig(out + "07_layer_check_v2_1_vs_v2_2.png"); plt.close(fig)

cfgs = ["INT8", "M0", "M1", "M2", "M3", "INT4"]
d = {k: json.load(open(f"quantization/results/full/{k}.json")) for k in cfgs + ["FP32"]}
base = d["FP32"]["wikitext_ppl"]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
for i, k in enumerate(cfgs[::-1]):
    v = 100 * (d[k]["wikitext_ppl"] / base - 1)
    ax.barh(i, v, color=ORANGE if k == "INT8" else BLUE, height=0.6)
    ax.text(v + 0.3, i, f"+{v:.2f}%   ({d[k]['MB_per_token']:.0f} MB/token)", va="center", color=TXT)
ax.set_yticks(range(len(cfgs)), [("INT8 (on the board)" if k == "INT8" else k) for k in cfgs[::-1]])
ax.set_xlim(0, 24); ax.set_xlabel(f"WikiText-2 perplexity increase vs FP32 (FP32 = {base:.2f}, {d['FP32']['MB_per_token']:.0f} MB/token)")
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("Quantization configs: accuracy cost and weight traffic", loc="left", fontweight="bold", color=TXT, fontsize=13)
fig.tight_layout(); fig.savefig(out + "08_quantization_ppl_vs_size.png")
