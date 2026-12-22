"""The descriptive robustness checks (scripts/review_checks.py; Stage 11)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import review_checks as rc  # noqa: E402
from allocation.core import Reviewer, cvar, mode_errors  # noqa: E402


def test_decompose_adds_up_to_j_sim():
    rng = np.random.default_rng(1)
    Lam = rng.gamma(2.0, 50.0, size=(30, 48))
    C = 1000.0 + Lam + rng.normal(0, 5, size=Lam.shape)
    d = rc.decompose(C, Lam, lam=1.0, alpha=0.95)
    assert d["months"] == 30 * 48
    assert d["J_sim"] == pytest.approx(d["mean_C0"] + d["mean_Lambda"] + d["cvar_Lambda"])
    assert d["cvar_Lambda"] == pytest.approx(cvar(Lam.ravel(), 0.95))


def test_approval_never_beats_the_better_of_ai_and_person():
    """Under the derived reviewer, e(M3) >= min(e^AI, e^H) for every m >= 1 and every review quality d."""
    rng = np.random.default_rng(7)
    e_ai, e_h = rng.uniform(0, 0.6, 20000), rng.uniform(0, 0.3, 20000)
    m, d = rng.uniform(1, 4, 20000), rng.uniform(0, 1, 20000)
    e3 = rc.approval_error(e_ai, e_h, d, m)
    assert np.all(e3 >= np.minimum(e_ai, e_h) - 1e-12)
    # equal to the model's own formula (allocation.core.mode_errors, column M3)
    rv = Reviewer("derived", beta0=0.0, s=0.0, beta_max=1.0, rho0=1.0, m=1.83)
    n = 50
    E = mode_errors(e_h[:n], np.zeros(n), e_ai[:n], np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
                    np.zeros(n), np.zeros(n), np.ones(n), e_h[:n], 0.6, rv)
    assert np.allclose(E[:, 4], rc.approval_error(e_ai[:n], e_h[:n], 0.6, 1.83))


def test_binding():
    assert rc.binding([0.517, 0.517, np.nan], 0.517) == (False, 0.0)
    b, drop = rc.binding([0.517, 0.40], 0.517)
    assert b and drop == pytest.approx(0.117)
    assert rc.binding([np.nan], 0.517) == (False, 0.0)


@pytest.mark.skipif(not (rc.STAGE9 / "analysis" / "paired.csv").exists(), reason="no Stage 9 analysis tables")
def test_the_robustness_table_counts_every_family_and_backs_the_statement():
    """The robustness statement may say "never" only where the table counts zero."""
    rows = rc.robust()
    fams = {r["family"] for r in rows}
    assert {"Layer A", "Layer C", "phase grids", "one-at-a-time sweeps", "sensitivity cases", "added runs",
            "Layer B", "regime-change grid", "mode map"} <= fams
    p8p6 = [r for r in rows if r["measure"] == "P8 against P6"]
    assert p8p6 and all(r["rows"] == r["better"] + r["equivalent"] + r["inconclusive"] + r["worse"] for r in p8p6)
    assert all(r["worse"] == 0 for r in p8p6)
    assert all(r["with_approval"] == 0 for r in rows if r["measure"] == "P8 plans with approval")
