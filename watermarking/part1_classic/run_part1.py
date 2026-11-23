"""Make every figure and table for Part 1.  Run:  uv run python -m part1_classic.run_part1"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.fft import idctn
from scipy.stats import binom
from skimage import data

from common.attacks import EDITS
from common.message import MESSAGE
from common.scorecard import save_csv, score
from part1_classic import charts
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

# Guessing 32 bits at random gets between 11 and 21 right 95% of the time (binomial, n=32, p=0.5).
GUESS_LO, GUESS_HI = 11, 21
assert abs(binom.cdf(GUESS_HI, 32, 0.5) - binom.cdf(GUESS_LO - 1, 32, 0.5) - 0.95) < 0.001
RANDOM_GUESS_RANGE = (100 * GUESS_LO / 32, 100 * GUESS_HI / 32)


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


# ---------- figures that don't need scores ----------

def fig_bitplanes():
    """One panel per binary digit of the RED value (the channel LSB writes to): white = 1, black = 0."""
    red = COFFEE[..., 0]
    planes = [((red >> b) & 1) * 255 for b in range(7, -1, -1)]
    worth = [128, 64, 32, 16, 8, 4, 2, 1]
    titles = [f"{i + 1}{'st' if i == 0 else 'nd' if i == 1 else 'rd' if i == 2 else 'th'} digit (worth {w})"
              for i, w in enumerate(worth)]
    titles[0] += "\nmost important"; titles[-1] += "\nleast important"
    show_images(planes, titles, "p1_lsb_bitplanes.png", cols=4, size=3.2)


def fig_message_bits():
    """CAFE -> character codes -> 8 binary digits each = 32 bits."""
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.axis("off"); ax.set_xlim(0, 4); ax.set_ylim(0, 3)
    for i, ch in enumerate(MESSAGE):
        code = ord(ch)
        x = i + 0.5
        ax.text(x, 2.5, ch, ha="center", va="center", fontsize=22, weight="bold", color=INK)
        ax.text(x, 1.6, f"code {code}", ha="center", va="center", fontsize=11, color=INK2)
        ax.text(x, 0.7, format(code, "08b"), ha="center", va="center", fontsize=15,
                family="monospace", color=BLUE)
        ax.annotate("", (x, 1.95), (x, 2.2), arrowprops=dict(arrowstyle="->", color=INK2))
        ax.annotate("", (x, 1.05), (x, 1.3), arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_title("4 letters × 8 binary digits = 32 bits", fontsize=12, color=INK)
    save(fig, "p1_message_bits.png")


def fig_dct_patterns():
    fig, axes = plt.subplots(8, 8, figsize=(6, 6))
    for u in range(8):
        for v in range(8):
            c = np.zeros((8, 8)); c[u, v] = 1
            axes[u, v].imshow(idctn(c, norm="ortho"), cmap="gray")
            axes[u, v].axis("off")
    fig.suptitle("The 64 DCT frequency patterns of an 8×8 block\n(low at top-left, high at bottom-right)", fontsize=11)
    fig.tight_layout()
    save(fig, "p1_dct_64_patterns.png")


def fig_dct_which_stripes():
    grid = np.zeros((8, 8))
    for u in range(8):
        for v in range(8):
            grid[u, v] = 0 if u + v < 3 else (1 if 3 <= u + v <= 6 else 2)
    colors = np.array([[0.91, 0.91, 0.89], [0.16, 0.47, 0.84], [0.70, 0.70, 0.68]])
    fig, ax = plt.subplots(figsize=(4.6, 5.3))
    ax.imshow(colors[grid.astype(int)])
    for k in np.arange(-0.5, 8, 1):
        ax.axhline(k, color="white", lw=1.5); ax.axvline(k, color="white", lw=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [matplotlib.patches.Patch(color=colors[0], label="Low frequencies: what the picture looks like"),
               matplotlib.patches.Patch(color=colors[1], label=f"Middle frequencies: we hide here ({len(MIDDLE)} patterns)"),
               matplotlib.patches.Patch(color=colors[2], label="High frequencies: fine detail JPEG mostly drops")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.02), frameon=False, fontsize=9,
              handlelength=1.2, handleheight=1.2)
    ax.set_title("Which of the 64 DCT patterns we use", fontsize=11)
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
    labels = ["Invisibility\n(nobody sees it)", "Capacity\n(how many bits)", "Robustness\n(survives edits)"]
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
    show_images([amplified], ["How much each pixel changed (changes ×50; mid-grey = no change)"],
                "p1_hook_diff_x50.png", size=6)
    fig_hook_pixels(dct_marked)


def fig_hook_pixels(dct_marked, y0=150, x0=300, n=5):
    """The red values of a 5x5 patch in photo A and photo B, and the difference."""
    a = COFFEE[y0:y0 + n, x0:x0 + n, 0].astype(int)
    b = dct_marked[y0:y0 + n, x0:x0 + n, 0].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, grid, title in zip(axes, [a, b, b - a], ["Photo A", "Photo B", "B minus A"]):
        ax.imshow(np.zeros((n, n)), cmap="Greys", vmin=0, vmax=1)
        for i in range(n):
            for j in range(n):
                v = grid[i, j]
                txt = f"{v:+d}" if title == "B minus A" and v else str(v)
                color = BLUE if title == "B minus A" and v else INK
                ax.text(j, i, txt, ha="center", va="center", fontsize=12, color=color)
        for k in np.arange(-0.5, n, 1):
            ax.axhline(k, color=GRID, lw=1); ax.axvline(k, color=GRID, lw=1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=12, color=INK)
    fig.suptitle("Red values (0–255) of the same 5×5 pixels", fontsize=12, color=INK)
    fig.tight_layout()
    save(fig, "p1_hook_pixels.png")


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


def survival_chart(results, path, title):
    charts.survival_chart(results, list(EDITS), RANDOM_GUESS_RANGE, path, title)


def main():
    fig_bitplanes(); fig_message_bits(); fig_dct_patterns(); fig_dct_which_stripes(); fig_edits_grid(); fig_tradeoff()

    methods = [LSB(), DCTSpreadSpectrum(), InvisibleWatermark("dwtDct"), InvisibleWatermark("dwtDctSvd"),
               TrustMarkMethod()]
    results = {m.name: score(m, COFFEE) for m in methods}
    for n, r in results.items():
        print(f"{n:34} {r['psnr']:5.1f} dB  " + "  ".join(f"{v:.2f}" for v in r["accuracy"].values()))

    dct_marked = results["DCT (ours)"]["marked"]
    fig_hook(dct_marked)
    fig_visible_vs_invisible(dct_marked)

    survival_chart({"LSB": results["LSB"]}, FIG / "p1_lsb_survival.png", "Method A, LSB: hidden in the last digit")
    survival_chart({"DCT (ours)": results["DCT (ours)"]}, FIG / "p1_dct_survival.png",
                   "Method B, our DCT: hidden in the middle frequencies")
    survival_chart({"dwtDct (library default)": results["invisible-watermark (dwtDct)"],
                    "dwtDctSvd": results["invisible-watermark (dwtDctSvd)"]},
                   FIG / "p1_iw_survival.png", "Method C, invisible-watermark: the two frequency methods")
    survival_chart({"TrustMark": results["TrustMark"]}, FIG / "p1_trustmark_survival.png",
                   "Method D, TrustMark: a trained neural network")

    four = {k: results[k] for k in ["LSB", "DCT (ours)", "invisible-watermark (dwtDctSvd)", "TrustMark"]}
    four = {{"invisible-watermark (dwtDctSvd)": "invisible-watermark"}.get(k, k): v for k, v in four.items()}
    charts.scorecard_heatmap(four, list(EDITS), RANDOM_GUESS_RANGE, FIG / "p1_scorecard_heatmap.png")
    save_csv(results, FIG / "p1_scorecard.csv")
    check_dwtdct_on_more_images()


if __name__ == "__main__":
    main()
