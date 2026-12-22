"""Misspecification: the true parameters of a replication (docs/simulator.md section 10; ADR 0021,
decision 12 and code step 4, point 8).

Every planning parameter with a Stage 4-6 range is drawn once per replication from triangular(low, base,
high), element by element and independently, from the replication's `params` stream:
- the task parameters (V, L, phi, eH, h0, hR, mu) and the arm's parameters (eAI, A, cAI, pi, eA, kappa);
- the fixed costs F per task and mode, and P per link;
- the factor, reviewer, wage, rule and scenario-v values.
The design and preference constants (f_a, f_b, lambda, alpha, rho_max) stay fixed. The pool hours H are
known to the planner: the true instance keeps the nominal H, so its s_pool is H / sum V' h0'. Every plan is
then judged on the true instance; the oracle is P8 planned on it (the Stage 9 runner calls the policy).

Dependence (ADR 0021, delegated review R2). "independent" (the default) draws every element on its own.
"class" (comonotone) uses one uniform per parameter class, shared by all its elements: every task's L at the
same quantile of its own range, every task's e^AI at the same quantile of its own, and so on for F and P; each
scalar is its own class. The stream is consumed exactly as in the independent design (one uniform per
element, always), so no other draw moves.
"""

from __future__ import annotations

import numpy as np

from allocation.data import build_instance

from . import rng as rngmod

ARRAYS = ("V", "L", "phi", "eH", "h0", "hR", "mu", "eAI", "A", "cAI", "pi", "eA", "kappa")
SCALARS = ("beta0", "s", "m", "rho0", "beta_max", "var_D", "var_S", "rho_D", "rho_S", "w", "eR", "cR",
           "r0_v1", "o_v1", "tau_rules", "tau_AI", "tau_0", "gamma", "eta")
FIXED = ("f_a", "f_b", "lam", "alpha", "rho_max")
REGIME = ("chi", "nu")


DEPENDENCE = ("independent", "class")


def triangular(rng: np.random.Generator, lo, mode, hi, shared: bool = False) -> np.ndarray:
    """Element-wise triangular draws by the inverse distribution function; one uniform per element, always.

    The bounds are sorted and the mode is clipped into them; an element with lo == hi keeps its value.
    shared: every element uses the first of its uniforms (one quantile for the class, R2); the stream still
    advances by one uniform per element.
    """
    lo, mode, hi = (np.asarray(x, dtype=float) for x in (lo, mode, hi))
    a, b = np.minimum(np.minimum(lo, mode), hi), np.maximum(np.maximum(lo, mode), hi)
    c = np.clip(mode, a, b)
    u = rng.random(np.shape(c))
    if shared and u.size:
        u = np.full(np.shape(c), u.flat[0])
    width = b - a
    safe = np.where(width > 0, width, 1.0)
    fc = np.where(width > 0, (c - a) / safe, 0.0)
    left = a + np.sqrt(u * width * (c - a))
    right = b - np.sqrt((1.0 - u) * width * (b - c))
    return np.where(width > 0, np.where(u < fc, left, right), c)


def _global(inst, name: str) -> float:
    rv = inst.rv
    table = {"beta0": rv.beta0, "s": rv.s, "m": rv.m, "rho0": rv.rho0, "beta_max": rv.beta_max,
             "r0_v1": rv.r0, "o_v1": rv.o, "eR": float(inst.eR[0]), "cR": float(inst.cR[0])}
    if name in table:
        return float(table[name])
    if name in ("tau_rules", "tau_AI", "tau_0", "gamma", "eta"):
        return float(getattr(inst.regime, name)) if inst.regime is not None else float("nan")
    return float(getattr(inst, name))


def split_dependence(dependence: str) -> tuple[str, tuple]:
    """"<design>" or "<design>+hold:<name>,<name>" -> (design, held names) (ADR 0027, decision 5a)."""
    design, sep, rest = dependence.partition("+hold:")
    held = tuple(h for h in rest.split(",") if h) if sep else ()
    if design not in DEPENDENCE:
        raise ValueError(f"dependence must be one of {DEPENDENCE}, optionally with '+hold:<names>'")
    unknown = [h for h in held if h not in ARRAYS + SCALARS]
    if unknown or (sep and not held):
        raise ValueError(f"cannot hold {unknown or 'nothing'}: the held names must be drawn parameters")
    return design, held


def true_instance(arm: str, seed: int, reviewer: str = "derived", family: str = "probit", jev: bool = False,
                  regime: dict | None = None, values: dict | None = None, dependence: str = "independent"):
    """The true instance of a replication and the drawn values. values: fixed overrides of the nominal one.
    dependence: "independent" or "class" (comonotone within each parameter class; R2), optionally followed by
    "+hold:<names>": every value is drawn exactly as without it (the stream is consumed the same way), then the
    named parameters are reset to their nominal values (the post hoc run R2 of ADR 0027)."""
    dependence, held = split_dependence(dependence)
    shared = dependence == "class"
    values = dict(values or {})
    kw = dict(reviewer=reviewer, family=family, jev=jev, regime=regime, values=values)
    base = build_instance(arm, **kw)
    lo = build_instance(arm, levels={"*": "low"}, **kw)
    hi = build_instance(arm, levels={"*": "high"}, **kw)
    rng = rngmod.stream(seed, "params")
    drawn: dict = {}
    for name in ARRAYS:
        drawn[name] = triangular(rng, getattr(lo, name), getattr(base, name), getattr(hi, name), shared)
    drawn["V"] = np.rint(drawn["V"])
    for name in SCALARS:
        if base.regime is None and name in ("tau_rules", "tau_AI", "tau_0", "gamma", "eta"):
            continue
        drawn[name] = float(triangular(rng, _global(lo, name), _global(base, name), _global(hi, name)))
    drawn["F"] = triangular(rng, lo.F, base.F, hi.F, shared)
    links = base.P > 0
    P = np.zeros_like(base.P)
    P[links] = triangular(rng, lo.P[links], base.P[links], hi.P[links], shared)
    drawn["P"] = P
    if base.regime is not None:
        for name, a, c, b in (("chi", lo.regime.chi, base.regime.chi, hi.regime.chi),
                              ("nu", lo.regime.nu, base.regime.nu, hi.regime.nu)):
            drawn[name] = float(triangular(rng, a, c, b))
    for name in held:                                   # after every draw, so that no other value moves
        drawn[name] = np.array(getattr(base, name), dtype=float) if name in ARRAYS else _global(base, name)
    # the planner knows its own staff: keep the nominal pool hours
    drawn["s_pool"] = float(base.H / np.sum(drawn["V"] * drawn["h0"]))
    true = build_instance(arm, reviewer=reviewer, family=family, jev=jev, regime=regime,
                          values={**values, **{k: v for k, v in drawn.items()}})
    return true, drawn
