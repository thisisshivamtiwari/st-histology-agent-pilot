"""Figure for follow-up 2: median r per configuration and test, from results/v3/summary.json."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
ROOT = Path(__file__).resolve().parents[1]
S = json.load(open(ROOT / "results" / "v3" / "summary.json"))["configs"]
cfg = list(S); tests = [("coronal_blocked", "coronal, blocked CV"), ("sagittal_blocked", "sagittal, blocked CV"), ("cross", "coronal -> sagittal")]
lab = {"A": "A DINOv2 hires", "B": "B DINOv2 full", "C": "C Phikon full", "D": "D Phikon full + stain", "E": "E DINOv2 full + stain"}
fig, ax = plt.subplots(figsize=(8, 4)); w = 0.16; x = np.arange(len(tests))
for i, c in enumerate(cfg):
    ax.bar(x + (i - 2) * w, [S[c][t]["median_r"] for t, _ in tests], w, label=lab[c])
ax.axhline(0.10, ls="--", c="grey", lw=0.8); ax.axhline(0.05, ls=":", c="grey", lw=0.8)
ax.set_xticks(x, [n for _, n in tests]); ax.set_ylabel("median Pearson r over genes"); ax.legend(fontsize=8, frameon=False)
ax.set_title("Follow-up 2: encoder, resolution, stain matching (dashed 0.10, dotted 0.05 = failure lines)", fontsize=9)
fig.tight_layout(); fig.savefig(ROOT / "results" / "v3" / "encoders.png", dpi=150); print("saved")
