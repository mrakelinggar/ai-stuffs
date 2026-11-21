"""Make every figure and table for Part 1.  Run:  uv run python -m part1_classic.run_part1"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.fft import idctn
from skimage import data

from common.attacks import EDITS
from common.message import MESSAGE
from common.scorecard import save_csv, score
from part1_classic.adapters import InvisibleWatermark, TrustMarkMethod
from part1_classic.dct import MIDDLE, DCTSpreadSpectrum
from part1_classic.lsb import LSB

FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)

# Chart style: light surface, recessive axes, one blue for single series (dataviz reference palette).
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
})

COFFEE = data.coffee()          # CC0 photo bundled with scikit-image, 400 x 600 pixels


def save(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def show_images(images, titles, name, cols=None, size=4.0):
    cols = cols or len(images)
    rows = int(np.ceil(len(images) / cols))
    aspect = images[0].shape[0] / images[0].shape[1]          # height / width of the pictures
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, rows * (size * aspect + 0.45)))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, im, t in zip(np.ravel(axes), images, titles):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_title(t, fontsize=11, color=INK)
    fig.tight_layout()
    save(fig, name)


def survival_chart(results, name, title):
    """Bars: share of the 32 bits that came back after each edit. One series per method."""
    edits = list(EDITS)
    x = np.arange(len(edits))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    n = len(results)
    width = 0.7 / n
    for i, (label, r) in enumerate(results.items()):
        values = [100 * r["accuracy"][e] for e in edits]
        bars = ax.bar(x + (i - (n - 1) / 2) * width, values, width * 0.92,
                      color=[BLUE, ORANGE][i], label=label, zorder=3)
        if n == 1:
            ax.bar_label(bars, fmt="%.0f%%", fontsize=9, color=INK2, padding=2)
        else:   # grouped bars: only label the ones too short to see
            for bar, v in zip(bars, values):
                if v < 5:
                    ax.text(bar.get_x() + bar.get_width() / 2, 2, f"{v:.0f}%", ha="center",
                            va="bottom", fontsize=9, color=INK2)
    ax.axhline(50, color=INK2, lw=1, ls="--", zorder=2)
    ax.text(len(edits) - 0.5, 50, "  coin flip\n  = message lost", ha="left", va="center",
            fontsize=9, color=INK2, clip_on=False)
    ax.set_xticks(x, edits, rotation=20, ha="right")
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("bits that came back right")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    if n > 1:
        ax.legend(frameon=False, loc="lower left", fontsize=9)
    save(fig, name)


# ---------- figures that don't need scores ----------

def fig_bitplanes():
    gray = np.round(COFFEE.mean(axis=2)).astype(np.uint8)
    planes = [((gray >> b) & 1) * 255 for b in range(7, -1, -1)]
    titles = ["1st digit (most important)", "2nd digit", "3rd digit", "4th digit",
              "5th digit", "6th digit", "7th digit", "8th digit (least important)"]
    show_images(planes, titles, "p1_lsb_bitplanes.png", cols=4, size=3.2)


def fig_dct_patterns():
    fig, axes = plt.subplots(8, 8, figsize=(6, 6))
    for u in range(8):
        for v in range(8):
            c = np.zeros((8, 8)); c[u, v] = 1
            axes[u, v].imshow(idctn(c, norm="ortho"), cmap="gray")
            axes[u, v].axis("off")
    fig.suptitle("The 64 stripe patterns of an 8×8 block\n(broad at top-left, fine at bottom-right)", fontsize=11)
    fig.tight_layout()
    save(fig, "p1_dct_64_patterns.png")


def fig_dct_which_stripes():
    grid = np.zeros((8, 8))
    for u in range(8):
        for v in range(8):
            grid[u, v] = 0 if u + v < 3 else (1 if 3 <= u + v <= 6 else 2)
    colors = np.array([[0.91, 0.91, 0.89], [0.16, 0.47, 0.84], [0.70, 0.70, 0.68]])
    fig, ax = plt.subplots(figsize=(4.6, 4.6))
    ax.imshow(colors[grid.astype(int)])
    for k in np.arange(-0.5, 8, 1):
        ax.axhline(k, color="white", lw=1.5); ax.axvline(k, color="white", lw=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.9, 0.9, "broad\n(the picture)", ha="center", va="center", fontsize=8, color=INK)
    ax.text(3.5, 3.0, "middle:\nwe hide here", ha="center", va="center", fontsize=10, color="white", weight="bold")
    ax.text(6.3, 6.3, "fine\n(JPEG drops)", ha="center", va="center", fontsize=8, color=INK)
    ax.set_title(f"Which of the 64 patterns we use ({len(MIDDLE)} of them)", fontsize=11)
    save(fig, "p1_dct_which_stripes.png")


def fig_edits_grid():
    y0, x0, s = 60, 180, 200                   # zoom on the cup's rim so the damage is visible
    crops = [e(COFFEE)[y0:y0 + s, x0:x0 + s] for e in EDITS.values()]
    show_images(crops, list(EDITS), "p1_edits_grid.png", cols=3, size=2.6)


def fig_tradeoff():
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    pts = np.array([[0.5, 0.95], [0.05, 0.12], [0.95, 0.12]])
    ax.fill(*pts.T, color="#cde2fb", zorder=1)
    ax.plot(*np.vstack([pts, pts[:1]]).T, color=BLUE, lw=2, zorder=2)
    labels = ["Invisible\n(nobody sees it)", "Carries lots of data\n(many bits)", "Survives edits\n(JPEG, resizing…)"]
    offsets = [(0, 0.08), (-0.02, -0.12), (0.02, -0.12)]
    for (x, y), t, (dx, dy) in zip(pts, labels, offsets):
        ax.text(x + dx, y + dy, t, ha="center", va="center", fontsize=10, color=INK)
    ax.text(0.5, 0.42, "push one corner\nand the others\npull back", ha="center", fontsize=9, color=INK2)
    ax.set_xlim(-0.25, 1.25); ax.set_ylim(-0.12, 1.12); ax.axis("off")
    save(fig, "p1_tradeoff_triangle.png")


def fig_visible_vs_invisible(dct_marked):
    vis = Image.fromarray(COFFEE).convert("RGBA")
    layer = Image.new("RGBA", vis.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    font = ImageFont.load_default(size=56)
    draw.text((vis.width - 330, vis.height - 95), "© CAFE", font=font, fill=(255, 255, 255, 150))
    visible = np.array(Image.alpha_composite(vis, layer).convert("RGB"))
    show_images([visible, dct_marked], ["Visible watermark", "Invisible watermark (hidden inside)"],
                "p1_visible_vs_invisible.png", size=4.5)


def fig_hook(dct_marked):
    show_images([COFFEE, dct_marked], ["Photo A", "Photo B"], "p1_hook_side_by_side.png", size=4.5)
    diff = dct_marked.astype(float).mean(axis=2) - COFFEE.astype(float).mean(axis=2)
    amplified = np.clip(128 + 50 * diff, 0, 255)
    show_images([amplified], ["Photo B minus photo A, made 50× stronger"], "p1_hook_diff_x50.png", size=6)


def fig_scorecard(results):
    names = list(results)
    edits = list(EDITS)
    grid = np.array([[100 * results[n]["accuracy"][e] for e in edits] for n in names])
    fig, ax = plt.subplots(figsize=(10, 0.65 * len(names) + 1.6))
    ax.imshow(grid, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#f0efec", "#cde2fb", "#6da7ec", "#2a78d6", "#184f95"]), vmin=40, vmax=100, aspect="auto")
    for i in range(len(names)):
        for j in range(len(edits)):
            v = grid[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=10,
                    color="white" if v >= 85 else INK)
    ax.set_xticks(range(len(edits)), edits, rotation=20, ha="right")
    ax.set_yticks(range(len(names)), [f"{n}  ({results[n]['psnr']:.0f} dB)" for n in names])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Bits that came back right (50% = coin flip).  dB = how invisible: higher is harder to see",
                 loc="left", fontsize=11)
    save(fig, "p1_scorecard_heatmap.png")


def check_dwtdct_on_more_images():
    """Is the default dwtDct's JPEG weakness specific to our coffee photo? Try four more images."""
    from common.scorecard import bit_accuracy
    from common.message import MESSAGE_BITS
    lines = ["image,method,no_edit,jpeg90,jpeg75,jpeg50"]
    for img_name in ["coffee", "astronaut", "chelsea", "rocket", "immunohistochemistry"]:
        img = getattr(data, img_name)()
        for method in ("dwtDct", "dwtDctSvd"):
            m = InvisibleWatermark(method)
            marked = m.embed(img, MESSAGE_BITS)
            accs = [bit_accuracy(m.extract(EDITS[e](marked))) for e in ["No edit", "JPEG 90", "JPEG 75", "JPEG 50"]]
            lines.append(",".join([img_name, method, *(f"{a:.2f}" for a in accs)]))
    (FIG / "p1_iw_more_images.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    fig_bitplanes(); fig_dct_patterns(); fig_dct_which_stripes(); fig_edits_grid(); fig_tradeoff()

    methods = [LSB(), DCTSpreadSpectrum(), InvisibleWatermark("dwtDct"), InvisibleWatermark("dwtDctSvd"),
               TrustMarkMethod()]
    results = {m.name: score(m, COFFEE) for m in methods}
    for n, r in results.items():
        print(f"{n:34} {r['psnr']:5.1f} dB  " + "  ".join(f"{v:.2f}" for v in r["accuracy"].values()))

    dct_marked = results["DCT (ours)"]["marked"]
    fig_hook(dct_marked)
    fig_visible_vs_invisible(dct_marked)

    survival_chart({"LSB": results["LSB"]}, "p1_lsb_survival.png", "Method A, LSB: hidden in the last digit")
    survival_chart({"DCT (ours)": results["DCT (ours)"]}, "p1_dct_survival.png",
                   "Method B, our DCT: hidden in the middle stripes")
    survival_chart({"dwtDct (library default)": results["invisible-watermark (dwtDct)"],
                    "dwtDctSvd": results["invisible-watermark (dwtDctSvd)"]},
                   "p1_iw_survival.png", "Method C, invisible-watermark: the two frequency methods")
    survival_chart({"TrustMark": results["TrustMark"]}, "p1_trustmark_survival.png",
                   "Method D, TrustMark: a trained neural network")

    four = {k: results[k] for k in ["LSB", "DCT (ours)", "invisible-watermark (dwtDctSvd)", "TrustMark"]}
    four = {{"invisible-watermark (dwtDctSvd)": "invisible-watermark"}.get(k, k): v for k, v in four.items()}
    fig_scorecard(four)
    save_csv(results, FIG / "p1_scorecard.csv")
    check_dwtdct_on_more_images()


if __name__ == "__main__":
    main()
