"""Figure 1 from figure1_data.json (plain matplotlib). usage: python figure1.py OUT.png"""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

data = json.loads((Path(__file__).parent/"figure1_data.json").read_text())
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "ytick.labelsize": 7,
                     "xtick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False, "savefig.dpi": 400})
fig, axs = plt.subplots(2, 2, figsize=(7, 3.9), sharey=True, sharex="col", layout="constrained")
y = np.arange(4)[::-1]
for (label, (n, arms)), (a, b) in zip(data.items(), axs):
    def col(key):
        v = np.array([arm[key] for arm in arms.values()])
        return v[:, 0], [v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]]
    for key, fmt, color, name in (("p", "s", "#5A5A5A", "Target calls"), ("q", "o", "#0B5FA5", "Drafter calls")):
        x, err = col(key)
        a.errorbar(x, y, xerr=err, fmt=fmt, color=color, ms=5, label=name)
    a.set(xlim=(0, 132), yticks=y, yticklabels=list(arms), title=f"{label} ({n} prompts)")
    (rest, _), (draft, _), (total, err) = col("rest"), col("draft"), col("ms")
    b.barh(y, rest, .62, color="#D0D0D0", edgecolor="#6B6B6B", hatch="////", label="Target and all else")
    b.barh(y, draft, .62, left=rest, color="#0B5FA5", label="Drafter")
    b.errorbar(total, y, xerr=err, fmt="none", ecolor="black", capsize=2)
    b.set_xlim(0, 45)
axs[1, 0].set_xlabel("Model calls per 100 output tokens")
axs[1, 1].set_xlabel("Time per output token (ms)")
handles = [h for ax in axs[0] for h in ax.get_legend_handles_labels()[0]]
fig.legend(handles=handles, loc="outside lower center", ncols=4)
fig.savefig(sys.argv[1])
