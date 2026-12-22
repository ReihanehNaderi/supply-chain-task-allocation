"""The levers of the Stage 9 design (ADR 0022, decisions 5, 8 and 10; src/experiments/levers.py).
Synthetic instances only (ADR 0021, decision 16)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sim_helpers import TASKS, catalogue_instance, with_regime  # noqa: E402  (puts src on the path)
from allocation_helpers import params_of, raw_of, synthetic  # noqa: E402
from reference import enumerate_model  # noqa: E402
from allocation import M4  # noqa: E402
from allocation.milp import solve  # noqa: E402
from allocation.scenarios import planning  # noqa: E402
from experiments import levers  # noqa: E402

E3 = [t for t in TASKS if t.startswith("E3-")]
TIE = 1e-7


def changed_fields(a, b) -> set:
    out = set()
    for k, v in vars(a).items():
        if k.startswith("_") or k in ("provenance", "Lt", "H", "roc", "hours", "opcost", "K"):
            continue
        w = getattr(b, k)
        if isinstance(v, np.ndarray):
            if v.shape != w.shape or not np.array_equal(v, w):
                out.add(k)
        elif v != w:
            out.add(k)
    return out


# ---- P_scale --------------------------------------------------------------------------------------
def test_scale_P_rebuilds_L_tilde():
    inst = catalogue_instance(2)
    for k in (0.0, 0.5, 1.0, 1.75):
        sc = levers.scale_P(inst, k)
        want = np.linalg.solve(np.eye(inst.n) - k * inst.P, inst.L)
        assert np.allclose(sc.Lt, want, rtol=1e-12, atol=0)
    assert np.array_equal(levers.scale_P(inst, 1.0).Lt, inst.Lt)
    assert changed_fields(inst, levers.scale_P(inst, 1.5)) == {"P"}


def test_scale_P_keeps_intensities_probabilities():
    inst = catalogue_instance(2)
    top = float(inst.P.max())
    levers.scale_P(inst, 1.0 / top)                     # exactly at the bound
    with pytest.raises(ValueError):
        levers.scale_P(inst, 1.01 / top)
    with pytest.raises(ValueError):
        levers.scale_P(inst, -0.1)


def test_catalogue_P_is_acyclic():
    """The 39 links are acyclic, so the spectral radius of P is 0 at every scale (ADR 0022)."""
    inst = catalogue_instance(2)
    assert np.allclose(np.linalg.matrix_power(inst.P, inst.n), 0.0)


# ---- the dispersion construct k --------------------------------------------------------------------
def test_disperse_keeps_the_mean_and_scales_the_cv():
    inst = catalogue_instance(4)
    inst = replace(inst, eAI=np.where(np.arange(inst.n) % 3 == 0, 0.0, inst.eAI))    # zeros, as in Stage 5
    cv0 = levers.cv(inst.eAI)
    for k in (0.0, 0.25, 0.5, 1.0):
        d = levers.disperse_eai(inst, k)
        assert d.eAI.mean() == pytest.approx(inst.eAI.mean(), abs=1e-12)
        assert levers.cv(d.eAI) == pytest.approx(k * cv0, rel=1e-9, abs=1e-12)
        assert (d.eAI >= 0).all() and (d.eAI <= inst.eAI.max() + 1e-15).all()
    assert np.array_equal(levers.disperse_eai(inst, 1.0).eAI, inst.eAI)
    assert changed_fields(inst, levers.disperse_eai(inst, 0.5)) == {"eAI"}
    for bad in (-0.1, 1.01):
        with pytest.raises(ValueError):
            levers.disperse_eai(inst, bad)


# ---- the AI-accuracy multiplier -----------------------------------------------------------------------
def test_ai_accuracy_scales_and_caps():
    inst = catalogue_instance(4)
    assert np.array_equal(levers.ai_accuracy(inst, 1.0).eAI, inst.eAI)
    four = levers.ai_accuracy(inst, 4.0)
    assert np.allclose(four.eAI, np.minimum(1.0, 4 * inst.eAI)) and np.allclose(four.eA, np.minimum(1.0, 4 * inst.eA))
    assert four.eAI.max() <= 1.0 and four.eA.max() <= 1.0
    assert (levers.ai_accuracy(inst, 0.0).eAI == 0).all()
    assert changed_fields(inst, levers.ai_accuracy(inst, 2.0)) <= {"eAI", "eA"}


def test_ai_accuracy_ceiling_lifted_touches_zero_rates_only():
    inst = catalogue_instance(4)
    zero = np.arange(inst.n) % 4 == 0
    base = replace(inst, eAI=np.where(zero, 0.0, inst.eAI), eA=np.where(zero, 0.0, inst.eA))
    high = replace(inst, eAI=inst.eAI * 1.5 + 0.01, eA=inst.eA * 1.5 + 0.01)
    lifted = levers.ai_accuracy(base, 1.0, high=high)
    assert np.array_equal(lifted.eAI[~zero], base.eAI[~zero])
    assert np.allclose(lifted.eAI[zero], high.eAI[zero]) and np.allclose(lifted.eA[zero], high.eA[zero])
    assert np.allclose(levers.ai_accuracy(base, 2.0, high=high).eAI, np.minimum(1.0, 2 * lifted.eAI))


# ---- m = 1 for tasks checked against a document -----------------------------------------------------
def test_doc_checked_m_sets_the_thirteen_tasks():
    inst = catalogue_instance(6)
    d = levers.doc_checked_m(inst)
    m = np.asarray(d.rv.m_task)
    doc = np.array([t in levers.DOC_TYPES for t in inst.decision_type])
    assert doc.sum() == 13
    assert (m[doc] == 1.0).all() and (m[~doc] == inst.rv.m).all()
    assert d.hash() != inst.hash() and changed_fields(inst, d) == {"rv"}


# ---- the M4 exclusion lifted -------------------------------------------------------------------------
def test_lift_m4_changes_two_cells():
    inst = catalogue_instance(6)
    pos = {t: i for i, t in enumerate(inst.task_ids)}
    assert not inst.feasible[pos["E3-06"], M4] and not inst.feasible[pos["E3-07"], M4]
    lifted = levers.lift_m4(inst)
    diff = np.argwhere(lifted.feasible != inst.feasible)
    assert sorted(map(tuple, diff)) == sorted([(pos["E3-06"], M4), (pos["E3-07"], M4)])


# ---- the single-firm sub-instance -----------------------------------------------------------------------
def test_subset_keeps_the_full_chain_multiplier_and_its_own_pool():
    inst = levers.doc_checked_m(with_regime(catalogue_instance(8, scarcity=0.5)))
    sub = levers.subset(inst, E3)
    pos = [inst.task_ids.index(t) for t in E3]
    assert sub.task_ids == E3 and sub.n == 18
    assert np.allclose(sub.Lt, inst.Lt[pos], rtol=1e-12, atol=0)
    assert not sub.P.any()
    assert sub.H == pytest.approx(inst.s_pool * float(np.sum(inst.V[pos] * inst.h0[pos])))
    assert np.array_equal(sub.feasible, inst.feasible[pos]) and np.array_equal(sub.F, inst.F[pos])
    assert np.array_equal(sub.regime.exposed, inst.regime.exposed[pos])
    assert np.array_equal(sub.regime.step_stale, inst.regime.step_stale[pos])
    assert sub.rv.m_task == tuple(np.asarray(inst.rv.m_task)[pos].tolist())
    assert sub.decision_type == [inst.decision_type[i] for i in pos]


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_subset_milp_ties_enumeration(seed):
    """The sub-instance is an ordinary instance: the MILP on it ties the independent enumeration (ADR 0020)."""
    full = synthetic(5, seed, scarcity=0.6)
    full = replace(full, P=np.triu(np.full((5, 5), 0.2), 1))      # links from the dropped tasks into the kept ones
    sub = levers.subset(full, ["T3", "T4"])
    s = planning(sub, q=200, seed=500 + seed)
    res = solve(sub, s, gap=1e-9)
    ref = enumerate_model.solve(params_of(sub), raw_of(s))
    if ref["modes"] is None:
        assert res["status"] == 2
        return
    assert res["status"] == 0
    assert res["objective"] == pytest.approx(ref["objective"], rel=TIE)


def test_combine_modes():
    full = np.zeros(len(TASKS), dtype=int)
    out = levers.combine_modes(full, [4] * len(E3), TASKS, E3)
    for i, t in enumerate(TASKS):
        assert out[i] == (4 if t in E3 else 0)
