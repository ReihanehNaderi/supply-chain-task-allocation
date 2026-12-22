"""Monthly common factors of the simulator (ADR 0021, decision 7; ADR 0015 amendment 2; the simulator specification in online supplement S4
section 4). Synthetic instances only (ADR 0021, decision 16)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from allocation_helpers import synthetic  # noqa: E402  (puts src on the path)
from simulation.config import build_config  # noqa: E402
from simulation.factors import Factors, fixed_rates  # noqa: E402

MONTHS = 5_000


def months(inst, cfg, seed=1, drift=None, human_D=False, k=MONTHS):
    fac = Factors(inst, cfg, np.random.default_rng(seed), human_D=human_D)
    out = [fac.next_month(drift) for _ in range(k)]
    return out


def mc_close(sample: np.ndarray, target: np.ndarray, z: float = 4.5):
    """Monte Carlo agreement of monthly means, task by task, at z standard errors."""
    m, se = sample.mean(axis=0), sample.std(axis=0, ddof=1) / np.sqrt(sample.shape[0])
    ok = np.abs(m - target) <= z * se + 1e-12
    assert ok.all(), (m[~ok], target[~ok], se[~ok])


@pytest.mark.parametrize("family", ["probit", "gamma"])
def test_monthly_means_equal_the_base_errors(family):
    inst = synthetic(10, 5, family=family, rho_D=0.4, rho_S=0.1, var_D=0.6, var_S=0.3)
    res = months(inst, build_config())
    mc_close(np.array([r.p_ai for r in res]), inst.eAI)
    mc_close(np.array([r.p_a for r in res]), inst.eA)
    assert all(np.array_equal(r.e_h, inst.eH) for r in res[:50])        # people are not factor-driven


@pytest.mark.parametrize("persist", [0.0, 0.6])
def test_persistence_of_the_shared_difficulty(persist):
    inst = synthetic(4, 2, rho_D=0.4, rho_S=0.1)
    x = np.array([r.x_d for r in months(inst, build_config(values={"factor_persistence": persist}), k=12_000)])
    assert x.var() == pytest.approx(1.0, abs=0.07)                          # marginal unchanged
    assert np.corrcoef(x[1:], x[:-1])[0, 1] == pytest.approx(persist, abs=0.03)
    with pytest.raises(ValueError):
        Factors(inst, build_config(values={"factor_persistence": 1.0}), np.random.default_rng(0))


def test_factor_goes_with_the_model_identity():
    inst = synthetic(6, 3, rho_D=0.3, rho_S=0.3)
    inst = replace(inst, step_model=["M", "M", "M", "J", "J", "M"], agent_model=["M"] * 6)
    res = months(inst, build_config(), k=200)
    W = np.array([r.index_step for r in res])
    assert np.allclose(W[:, 0], W[:, 1]) and np.allclose(W[:, 3], W[:, 4])
    assert not np.allclose(W[:, 0], W[:, 3])
    # without a model factor every task shares one index
    same = months(replace(inst, rho_S=0.0), build_config(), k=50)
    Ws = np.array([r.index_step for r in same])
    assert np.allclose(Ws[:, 0], Ws[:, 3])


@pytest.mark.parametrize("family", ["probit", "gamma"])
def test_drift_raises_only_the_drifting_model(family):
    inst = synthetic(6, 4, family=family, rho_D=0.3, rho_S=0.2, var_D=0.5, var_S=0.3)
    inst = replace(inst, step_model=["M", "M", "M", "J", "J", "J"], agent_model=["M", "M", "M", "J", "J", "J"])
    cfg = build_config()
    base = months(inst, cfg, seed=9, k=300)
    drift = months(inst, cfg, seed=9, drift={"M": 0.5}, k=300)
    pb = np.array([r.p_ai for r in base])
    pd = np.array([r.p_ai for r in drift])
    pos = inst.eAI > 0
    assert np.all(pd[:, :3][:, pos[:3]] >= pb[:, :3][:, pos[:3]] - 1e-12)
    assert np.mean(pd[:, :3][:, pos[:3]] > pb[:, :3][:, pos[:3]]) > 0.9
    assert np.allclose(pd[:, 3:], pb[:, 3:])                                # same draws, other model untouched


@pytest.mark.parametrize("family", ["probit", "gamma"])
def test_human_D(family):
    inst = synthetic(8, 6, family=family, rho_D=0.4, rho_S=0.1, var_D=0.6, var_S=0.3)
    res = months(inst, build_config(), human_D=True)
    eh = np.array([r.e_h for r in res])
    mc_close(eh, inst.eH)
    assert eh.std(axis=0).min() > 0
    # people move with the shared difficulty, in the same direction as the AI step
    xd = np.array([r.x_d for r in res])
    assert np.corrcoef(xd, eh[:, 0])[0, 1] > 0.3


def test_fixed_rates_defaults_and_overrides():
    inst = synthetic(5, 1)
    r = fixed_rates(inst)
    assert np.array_equal(r.p_ai, inst.eAI) and np.array_equal(r.e_h, inst.eH)
    r2 = fixed_rates(inst, p_ai=0.5)
    assert np.all(r2.p_ai == 0.5) and np.array_equal(r2.p_a, inst.eA)
