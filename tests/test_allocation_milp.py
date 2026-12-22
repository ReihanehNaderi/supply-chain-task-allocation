"""Stage 7: the main MILP against the independent references (ADR 0020, decision 2).

On calibrated instances only agreement is asserted; no mode or objective value is printed (decision 9).
"""

from __future__ import annotations

import numpy as np
import pytest

from allocation_helpers import params_of, raw_of, synthetic
from allocation import MODES, milp
from allocation.data import ARMS, build_instance
from allocation.evaluate import evaluate
from allocation.scenarios import planning
from reference import enumerate_model, pulp_model

TIE = 1e-7


def _cases():
    rng = np.random.default_rng(2026)
    out = []
    for seed in range(40):
        n = int(rng.integers(3, 6))
        out.append((seed, n, float(rng.uniform(0.25, 1.2)), "derived" if seed % 4 else "global"))
    return out


@pytest.mark.parametrize("seed, n, scarcity, version", _cases())
def test_milp_ties_enumeration_on_small_instances(seed, n, scarcity, version):
    inst = synthetic(n, seed, scarcity=scarcity, version=version)
    s = planning(inst, q=200, seed=1000 + seed)
    res = milp.solve(inst, s, gap=1e-9)
    ref = enumerate_model.solve(params_of(inst), raw_of(s))
    if ref["modes"] is None:                       # no assignment fits the pool
        assert res["status"] == 2
        return
    assert res["status"] == 0, res["message"]
    assert res["objective"] == pytest.approx(ref["objective"], rel=TIE)
    ev = evaluate(inst, s, res["modes"])
    assert ev["objective"] == pytest.approx(res["objective"], rel=TIE)
    assert ev["rho"][0] <= inst.rho_max + 1e-9


@pytest.mark.parametrize("arm", sorted(ARMS))
@pytest.mark.parametrize("reviewer", ["derived", "global"])
def test_milp_ties_pulp_at_full_size(arm, reviewer):
    inst = build_instance(arm, reviewer=reviewer)
    s = planning(inst, q=200, seed=31)
    res = milp.solve(inst, s, gap=1e-9)
    ref = pulp_model.solve(params_of(inst), raw_of(s), gap=1e-9)
    assert res["status"] == 0 and ref["status"] == "Optimal"
    assert res["objective"] == pytest.approx(ref["objective"], rel=TIE)
    ev = evaluate(inst, s, res["modes"])
    assert ev["objective"] == pytest.approx(res["objective"], rel=TIE)


@pytest.mark.parametrize("seed", range(8))
def test_bands_and_fixed_point_never_beat_the_exact_formulation(seed):
    inst = synthetic(6, 500 + seed, scarcity=0.45 + 0.1 * seed)
    s = planning(inst, q=200, seed=seed)
    exact = milp.solve(inst, s, gap=1e-9)
    if exact["status"] != 0:
        pytest.skip("no feasible assignment")
    true_exact = evaluate(inst, s, exact["modes"])["objective"]
    bands = milp.solve_bands(inst, s, B=4, gap=1e-9)
    fp = milp.fixed_point(inst, s, gap=1e-9)
    for modes in (bands["modes"], fp["modes"]):
        ev = evaluate(inst, s, modes)
        if ev["rho"][0] <= inst.rho_max + 1e-9:
            assert ev["objective"] >= true_exact * (1 - TIE)


def test_milp_reports_versions_hash_and_gap():
    inst = synthetic(4, 7)
    res = milp.solve(inst, planning(inst, q=50))
    assert res["instance_hash"] == inst.hash()
    assert res["scipy"] and res["requested_gap"] == 1e-6
    assert res["highs"] != "unknown" and res["highs"].count(".") == 2
    assert set(MODES[m] for m in res["modes"]) <= set(MODES)
