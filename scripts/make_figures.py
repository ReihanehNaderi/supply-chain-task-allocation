"""Draw the figures of the article (Figures 1-8) and of the online supplement (Figure S1) from the result tables of
this package.

Every table is read through its manifest, so a table whose bytes differ from the recorded SHA-256 is refused. The
figures are written as PDF and PNG (600 dpi) to `article-figures/`, with `manifest.csv` naming each figure's source
tables and their SHA-256. Figure 2 takes its counts from `results/article-numbers.yml`.

Usage (from the root of the package):
    python scripts/make_figures.py [--out article-figures] [--only fig-h3 fig-when]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "manuscript"))

from experiments import reporting  # noqa: E402

import figstyle  # noqa: E402
import figures  # noqa: E402

STORE = ROOT / "results" / "stage9"
POSTHOC = ROOT / "results" / "stage11-posthoc"
PNG_DPI = 600

# The article's figure numbers: the order in which the article first cites them (Figure S1 is in the supplement).
ARTICLE_NUMBER = {"fig-model": "Figure 1", "fig-design": "Figure 2", "fig-h3": "Figure 3", "fig-modemap": "Figure 4",
                  "fig-when": "Figure 5", "fig-benchmarks": "Figure 6", "fig-misspec": "Figure 7",
                  "fig-posthoc": "Figure 8", "fig-notwin": "Figure S1"}


def load(store: Path = STORE, posthoc: Path = POSTHOC) -> tuple:
    """(tables, {name: sha256}) of the main analysis and, as "posthoc-<table>", of the post hoc runs."""
    T, hashes = figures.load_tables(Path(store))
    if (Path(posthoc) / "analysis" / reporting.MANIFEST).is_file():
        TP, HP = figures.load_tables(Path(posthoc))
        T.update({f"posthoc-{k}": v for k, v in TP.items()})
        hashes.update({f"posthoc-{k}": v for k, v in HP.items()})
    return T, hashes


def specs(T: dict) -> list:
    """(name, drawing function, source tables, function name) of every figure."""
    import fig_design
    import fig_model
    import fig_results as R
    return [("fig-model", fig_model.draw, [], "fig_model.draw"),
            ("fig-design", fig_design.draw, [], "fig_design.draw (counts from results/article-numbers.yml)"),
            ("fig-h3", lambda p: R.h3(p, T), ["points"], "fig_results.h3"),
            ("fig-modemap", lambda p: R.modemap(p, T), ["modemap"], "fig_results.modemap"),
            ("fig-benchmarks", lambda p: R.benchmarks(p, T), ["paired"], "fig_results.benchmarks"),
            ("fig-notwin", lambda p: R.notwin(p, T), ["notwin"], "fig_results.notwin"),
            ("fig-misspec", lambda p: R.misspec(p, T), ["paired"], "fig_results.misspec"),
            ("fig-posthoc", lambda p: R.posthoc(p, T), ["paired", "posthoc-paired"], "fig_results.posthoc"),
            ("fig-when", lambda p: R.when(p, T), ["tornado"], "fig_results.when")]


def draw(out: Path, only=None) -> list:
    T, hashes = load()
    plt = figures._plt()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, fn, sources, fname in specs(T):
        if only and name not in only:
            continue
        fig = fn(plt)
        if name not in ("fig-model", "fig-design"):
            figstyle.caption_from_title(fig)
            figstyle.size(fig, "full")
            figstyle.letters(fig)
        fig.savefig(out / f"{name}.pdf", facecolor=figstyle.SURFACE, metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(out / f"{name}.png", dpi=PNG_DPI, facecolor=figstyle.SURFACE)
        plt.close(fig)
        rows.append(dict(figure=name, article=ARTICLE_NUMBER[name], files=f"{name}.pdf;{name}.png",
                         sources=";".join(sources), source_sha256=";".join(hashes[s] for s in sources),
                         function=fname))
    if not only:
        reporting.write_csv(out / "manifest.csv", rows)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "article-figures")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    rows = draw(a.out, a.only)
    for r in rows:
        print(f"{r['article']:10} {r['figure']:15} <- {r['sources'] or '(drawn, no table)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
