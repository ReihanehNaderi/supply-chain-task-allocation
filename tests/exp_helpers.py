"""A synthetic stand-in for `allocation.data.build_instance`, with the same signature, for the Stage 9 runner's
tests, its `--synthetic` smoke runs and the dress rehearsal (ADR 0022). Every value comes from
`sim_helpers.catalogue_instance` (random, not calibration); levels and values move it in plausible directions,
so that every cell of the design builds and runs. Nothing here is a calibrated value."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from sim_helpers import catalogue_instance  # noqa: E402  (puts src on the path)
from allocation.data import Instance  # noqa: E402

ARM_SEED = {"opus": 11, "gemini": 12, "luna": 13}
ARRAYS = ("V", "L", "phi", "eH", "h0", "hR", "mu", "eAI", "A", "cAI", "pi", "eA", "kappa", "eR", "cR")
RV = ("beta0", "s", "m", "rho0", "beta_max")
SCALARS = ("w", "s_pool", "rho_max", "var_D", "var_S", "rho_D", "rho_S")
FACTOR = {"low": 0.8, "high": 1.2, "base": 1.0}


def synthetic_truth(spec, seed: int, dependence: str = "independent") -> Instance:
    """A stand-in for `simulation.perturb.true_instance`: the stand-in instance with its error rates and
    losses moved by a triangular factor on [0.8, 1.2] per element ("independent") or one per class ("class")."""
    from experiments import design
    inst = design.build(spec, builder=synthetic_builder)
    rng = np.random.default_rng([8_020_022, int(seed)])
    kw = {}
    for name in ("eAI", "eA", "eH", "L"):
        a = getattr(inst, name).astype(float)
        f = rng.triangular(0.8, 1.0, 1.2, size=1 if dependence == "class" else a.size)
        a = a * f
        kw[name] = np.minimum(1.0, a) if name != "L" else a
    return replace(inst, **kw)


def synthetic_builder(arm: str, levels: dict | None = None, values: dict | None = None, reviewer: str = "derived",
                      jev: bool = False, regime: dict | None = None, family: str = "probit") -> Instance:
    levels, values = dict(levels or {}), dict(values or {})
    inst = catalogue_instance(ARM_SEED.get(arm, 14) + (100 if jev else 0), scarcity=0.6, family=family,
                              version=reviewer, regime=regime is not None)
    star = levels.pop("*", None)
    if star in ("low", "high"):
        f = 0.7 if star == "low" else 1.3
        inst = replace(inst, eAI=np.minimum(1, inst.eAI * f), eA=np.minimum(1, inst.eA * f),
                       eH=np.minimum(1, inst.eH * f))
    for name, lv in levels.items():
        f = FACTOR[lv]
        if name in ARRAYS:
            a = getattr(inst, name) * f
            if name in ("phi", "eH", "eAI", "eA", "pi", "eR"):
                a = np.minimum(1.0, a)
            if name == "A":
                a = np.clip(a, 0.5, 0.999)
            inst = replace(inst, **{name: np.rint(a).astype(int) if name == "V" else a})
        elif name in RV:
            inst = replace(inst, rv=replace(inst.rv, **{name: getattr(inst.rv, name) * f}))
        elif name in SCALARS:
            inst = replace(inst, **{name: getattr(inst, name) * f})
        elif name in ("F", "P"):
            inst = replace(inst, **{name: getattr(inst, name) * f})
        elif name in ("nu", "chi", "tau_rules", "tau_AI", "tau_0", "gamma", "eta") and inst.regime is not None:
            inst = replace(inst, regime=replace(inst.regime, **{name: getattr(inst.regime, name) * f}))
        elif name in ("r0_v1", "o_v1"):
            key = "r0" if name == "r0_v1" else "o"
            inst = replace(inst, rv=replace(inst.rv, **{key: getattr(inst.rv, key) * f}))
    for name, v in values.items():
        if name in RV:
            inst = replace(inst, rv=replace(inst.rv, **{name: float(v)}))
        elif name in SCALARS:
            inst = replace(inst, **{name: float(v)})
        elif name in ("nu", "chi") and inst.regime is not None:
            inst = replace(inst, regime=replace(inst.regime, **{name: float(v)}))
        elif name in ("tau_AI", "tau_rules", "tau_0", "gamma", "eta") and inst.regime is not None:
            inst = replace(inst, regime=replace(inst.regime, **{name: float(v)}))
    if regime is not None and inst.regime is not None:
        inst = replace(inst, regime=replace(inst.regime, family=regime.get("family", "classification"),
                                            update=regime.get("update", "full"),
                                            escalation=regime.get("escalation", "none")))
        if inst.regime.months * inst.regime.p > 1.0:
            inst = replace(inst, regime=replace(inst.regime, chi=inst.regime.nu * inst.regime.months * 1.01))
    return inst
