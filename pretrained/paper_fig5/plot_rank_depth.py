"""Reproduce Figure 5 from the Oscar layer records. Requires TeX Live and pdftocairo."""
import csv
from pathlib import Path
from subprocess import run

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import numpy as np

out = Path(__file__).resolve().parent
data = out.parent
models = [("transformerpp-2.7b", "Transformer++", "#22649a", 32),
          ("mamba2attn-2.7b", "Mamba-2 hybrid", "#ad5429", 64)]
metrics = [("s2", "Second singular value", np.arange(1.5, 4.1, .5)),
           ("ratio", "Second / first singular value", np.arange(1, 9)/10),
           ("cos", "Mean absolute pairwise cosine", np.arange(1, 5)/5)]
# The manuscript includes the image at a width of 369 bp.
width, height = 369, 118.08
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Computer Modern Roman"],
    "text.usetex": True,
    "text.latex.preamble": r"\DeclareFontShape{OT1}{cmr}{m}{n}{<-5.8>cmr6 <5.8-6.9>cmr7 <6.9->cmr8}{}",
    "axes.titlesize": 7.5, "axes.titlepad": 2.65, "axes.labelsize": 6.02,
    "axes.labelpad": 2.15, "legend.fontsize": 5.4,
    "xtick.labelsize": 5.01, "ytick.labelsize": 5.01,
    "axes.linewidth": .41, "lines.linewidth": .76875, "grid.linewidth": .41,
    "xtick.major.size": 1.8, "ytick.major.size": 1.8,
    "xtick.major.pad": 1.8, "ytick.major.pad": 1.8,
    "xtick.major.width": .41, "ytick.major.width": .41,
})
fig, axes = plt.subplots(1, 3, figsize=(width / 72, height / 72))
fig.subplots_adjust(left=14.25/width, right=1-2.25/width,
                    bottom=18.25/height, top=1-12.25/height, wspace=16.5/106.5)

for stem, label, color, depth in models:
    with (data / (stem + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 16 * (depth + 1)
    x = np.arange(depth + 1) / depth
    for ax, (key, title, yticks) in zip(axes, metrics):
        vals = np.full((16, depth + 1), np.nan)
        for r in rows:
            vals[int(r["passage"]), int(r["layer"])] = float(r[key])
        assert np.isfinite(vals).all()
        lo, mid, hi = np.percentile(vals, [25, 50, 75], axis=0)
        ax.fill_between(x, lo, hi, color=color, alpha=.14, linewidth=.5125)
        ax.plot(x, mid, color=color, label=label)
        print(stem, key, len(x), "embedding and final medians", mid[0], mid[-1])

for ax, (_, title, yticks) in zip(axes, metrics):
    ax.set(title=title, xlabel="Relative depth")
    ax.xaxis.set_major_locator(FixedLocator(np.arange(6)/5))
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(alpha=.2)
axes[0].legend(loc="upper right", frameon=False, handlelength=2.1,
               labelspacing=.42, handletextpad=.7, borderaxespad=.45)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for ax in axes:
    b = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
    print("panel bounds (bp)", np.round(np.array(b.extents)*72, 2))
    assert b.x0 > 0 and b.y0 > 0 and b.x1*72 < width and b.y1*72 < height
fig.savefig(out / "rank_depth.pdf", metadata={"Title": "Token geometry in two pretrained models"})
run(["pdftocairo", "-png", "-singlefile", "-r", "600", str(out / "rank_depth.pdf"),
     str(out / "rank_depth")], check=True)
plt.close(fig)
