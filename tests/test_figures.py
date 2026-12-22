"""The Stage 10 figures (scripts/figures.py, scripts/figstyle.py; ADR 0023, decision 4): every figure of the fixed
list is written from the tables only, in every format (PDF, EPS, SVG, PNG; TIFF on request) at its print width,
with embedded TrueType fonts, no transparency, editable SVG text and a caption draft; the figure manifest names
each figure's sources and their hashes; a table that changed after its manifest was written is refused.
Synthetic tables only."""

from __future__ import annotations

import sys
from pathlib import Path

import warnings

import pymupdf
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import figures  # noqa: E402
import figstyle  # noqa: E402
from report_fixtures import write_store  # noqa: E402
from experiments import reporting  # noqa: E402

FIXED = {"F1a", "F1b", "F2", "F3", "F4", "F5-base", "F5-L", "F6", "F7-baseline", "F7-regime", "F8", "F9-GRID-1",
         "F9-GRID-4", "F9-GRID-5", "F10", "F11a-P8", "F11a-P6", "F11b", "F12", "F13", "F14", "F15"}


@pytest.fixture(scope="module")
def drawn(tmp_path_factory):
    root = tmp_path_factory.mktemp("figs")
    store, out, tif = root / "store", root / "fig", root / "tif"
    write_store(store)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = figures.run(store, out, log=lambda *_: None, tiff_dir=tif)
    return store, out, tif, rows, [str(w.message) for w in caught]


def test_every_figure_is_written_from_the_tables(drawn):
    store, out, tif, rows, _ = drawn
    assert {r["figure"] for r in rows} == FIXED
    for r in rows:
        files = r["files"].split(";")
        assert {Path(f).suffix for f in files} == {".pdf", ".eps", ".svg", ".png"}
        for f in files:
            assert (out / f).is_file() and (out / f).stat().st_size > 1000, f
        assert (tif / r["tiff"]).is_file()
        assert r["caption"].strip(), r["figure"]                 # the former title, now the caption draft
    man = reporting.read(out / "stage10-manifest.csv")
    hashes = {**reporting.manifest(store / "analysis"), **reporting.manifest(store / "analysis-extra")}
    for r in man:
        for src, h in zip(r["sources"].split(";"), r["source_sha256"].split(";")):
            assert hashes[src]["sha256"] == h


def test_print_size_fonts_transparency_and_editable_text(drawn):
    _, out, tif, rows, caught = drawn
    assert not [m for m in caught if "transparen" in m.lower()]           # PostScript has no transparency
    for r in rows:
        pdf = pymupdf.open(out / f"stage10-{r['figure']}.pdf")
        page = pdf[0]
        assert abs(page.rect.width / 72 * 25.4 - figstyle.WIDTH_MM["full"]) < 1.0, r["figure"]
        assert page.rect.height / 72 * 25.4 <= figstyle.MAX_HEIGHT_MM + 1.0, r["figure"]
        fonts = page.get_fonts()
        assert fonts and all(f[2] != "Type3" and f[1] != "n/a" for f in fonts), (r["figure"], fonts)
        assert any("Arial" in f[3] for f in fonts), r["figure"]
        assert "<text" in (out / f"stage10-{r['figure']}.svg").read_text(encoding="utf-8")
        assert page.get_text().strip(), r["figure"]                  # the labels are text, not outlines
        im = Image.open(tif / r["tiff"])
        assert round(im.info["dpi"][0]) == figstyle.TIFF_DPI and im.info.get("compression") == "tiff_lzw"


def test_a_changed_table_is_refused(tmp_path):
    store = tmp_path / "store"
    write_store(store)
    p = store / "analysis" / "points.csv"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from its manifest"):
        figures.run(store, tmp_path / "fig", log=lambda *_: None)


def test_no_figure_without_a_manifest(tmp_path):
    store = tmp_path / "store"
    write_store(store)
    (store / "analysis" / "manifest.csv").unlink()
    T, _ = figures.load_tables(store)
    assert "points" not in T                        # the frozen tables are not read without their manifest
