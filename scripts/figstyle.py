"""Journal-grade style and export for the Stage 10 figures (ADR 0023, decision 4).

The rules come from two sources:
- a journal's instructions for authors: "1200 dpi for
  line art, 600 dpi for grayscale and 300 dpi for colour, at the correct size", in PS, JPEG or TIFF;
- a publisher's guide to electronic artwork:
  - standard fonts (Times, Helvetica, Arial, Symbol), all embedded, one consistent size;
  - lines of at least 0.3 pt;
  - images at the size they are published, fitting a column or a page;
  - combination images at 600 dpi;
  - no caption or figure title in the image file;
  - printed in black and white, in colour online.

Neither source gives a width. So the full width is 165 mm and the half width is 80 mm, recorded as an
assumption in ADR 0023. The text height is at most 225 mm.

Formats, all from the same figure:
- PDF and EPS: vector, TrueType fonts embedded (fonttype 42);
- SVG: text kept as text, for the authors to edit;
- PNG: 300 dpi, for the results document;
- TIFF: 600 dpi, LZW, for submission.

Nothing is drawn with transparency, because PostScript has none.
"""

from __future__ import annotations

from pathlib import Path

MM = 1 / 25.4
WIDTH_MM = {"full": 165.0, "half": 80.0}
MAX_HEIGHT_MM = 225.0
FONT = "Arial"
SIZE_TEXT, SIZE_SMALL, SIZE_MIN = 8.0, 7.0, 6.0
LINE, AXIS_LINE = 0.75, 0.5
SURFACE = "#ffffff"           # print on white (T&F); the palette was validated on a near-white surface (#fcfcfb)
FORMATS = ("pdf", "eps", "svg", "png")
PNG_DPI, TIFF_DPI = 300, 600


def rc() -> dict:
    return {
        "font.family": "sans-serif", "font.sans-serif": [FONT, "Helvetica", "DejaVu Sans"],
        "font.size": SIZE_TEXT, "axes.titlesize": SIZE_TEXT, "axes.labelsize": SIZE_TEXT,
        "xtick.labelsize": SIZE_SMALL, "ytick.labelsize": SIZE_SMALL, "legend.fontsize": SIZE_SMALL,
        "axes.linewidth": AXIS_LINE, "lines.linewidth": LINE, "patch.linewidth": AXIS_LINE,
        "xtick.major.width": AXIS_LINE, "ytick.major.width": AXIS_LINE, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "legend.frameon": False, "hatch.linewidth": 0.5,
        # symbols (ρ_D, e^AI, s_pool, ...) as mathematics in the same embedded typeface
        "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold", "mathtext.default": "it",
    }


# Hatches that tell the six modes apart in greyscale print (colour is online only)
MODE_HATCH = {"M0": "", "M1": "////", "M2a": "....", "M2b": "xxxx", "M3": "\\\\\\\\", "M4": ""}

# Symbols for the variable names that reach a figure
SYMBOL = {"rho_D": r"$\rho_D$", "var_D": r"$\mathrm{Var}(D)$", "beta0": r"$\beta_0$", "s_pool": r"$s_\mathrm{pool}$",
          "P_scale": r"$P_\mathrm{scale}$", "tau_AI": r"$\tau_\mathrm{AI}$", "chi": r"$\chi$", "k": r"$k$",
          "s": r"$s$", "rho0": r"$\rho_0$", "nu": r"$\nu$"}


def symbol(name: str) -> str:
    return SYMBOL.get(name, name)


def apply(plt) -> None:
    plt.rcParams.update(rc())


def size(fig, width: str = "full") -> tuple:
    """Scale a figure to its print width, keeping its aspect, with the height capped at the text height."""
    w0, h0 = fig.get_size_inches()
    w = WIDTH_MM[width] * MM
    h = min(h0 * w / w0, MAX_HEIGHT_MM * MM)
    fig.set_size_inches(w, h)
    return w / MM, h / MM


def letters(fig) -> int:
    """(a), (b), ... at the top left of every visible panel with data, in reading order."""
    axes = [ax for ax in fig.axes if ax.get_visible() and ax.get_label() != "<colorbar>" and ax.has_data()]
    for k, ax in enumerate(axes):
        ax.text(-0.02, 1.02, f"({chr(ord('a') + k)})", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=SIZE_TEXT, fontweight="bold")
    return len(axes)


def caption_from_title(fig) -> str:
    """The figure title becomes the caption draft and leaves the image (T&F: no title in the image file)."""
    st = getattr(fig, "_suptitle", None)
    text = st.get_text() if st is not None else ""
    if st is not None:
        st.remove()
        fig._suptitle = None
    return text


def export(fig, base: Path, tiff_dir: Path | None = None) -> list:
    """Write every format; return the paths. TIFF only when tiff_dir is given (submission files)."""
    base = Path(base)
    out = []
    for ext in FORMATS:
        p = base.with_suffix(f".{ext}")
        fig.savefig(p, dpi=PNG_DPI if ext == "png" else None, facecolor=SURFACE)
        out.append(p)
    if tiff_dir is not None:
        Path(tiff_dir).mkdir(parents=True, exist_ok=True)
        p = Path(tiff_dir) / (base.name + ".tif")
        fig.savefig(p, dpi=TIFF_DPI, facecolor=SURFACE, pil_kwargs={"compression": "tiff_lzw"})
        out.append(p)
    return out
