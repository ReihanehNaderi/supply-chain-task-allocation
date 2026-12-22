"""Covalidation with the MILP (V7, V8), internal validity (V10) and commensurability (V13)
(ADR 0021, decision 15).

- V7, the fluid limit: under `physical_at_L` with an ample pool and no E4 documents, the mean monthly loss
  of the errors each task starts (propagation included) must equal V_i L~_i e_im at delta(0), the MILP's own
  expected loss. Acceptance: each plan's pooled loss within +-3 SE; each task within the Bonferroni bound at
  a family-wise level of 0.27%.
- V8, the crossflow (Wright & Bauer 1997, pp. 313-316): P8 plans, the simulator judges the plan, and the
  realised load, catch rate and M4 completion go back to the MILP through a filter, until the plan stops
  changing or ten rounds have run. The aggregation bias is reported, not graded.
- V10: the 95% bootstrap interval of J_sim over replications, by the number of replications.
- V13: the simulated cost per error of each physical mechanism, chain by chain, against L_i.

Worker functions return compact summaries (plain arrays), so replications can run in parallel processes.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from allocation import M3, M4
from allocation import milp
from allocation.core import beta, cvar, hardness
from allocation.evaluate import evaluate
from allocation.policies import nominal_errors
from allocation.scenarios import evaluation, planning

from .config import SimConfig, build_config
from .events import EFFECTS, Variant
from .run import ERROR_FREE, POLICY, simulate
from .scenarios import Scenario

FAMILY_LEVEL = 0.0027        # the family-wise level of +-3 SE (two-sided), as for V4
V7_POOL = 20.0               # an ample pool: the realised load stays below rho0, so delta = delta(0)
V13_POOL = 2.0               # all-M0 at a planned load of 0.5
COMMENSURATE = (1.0 / 3.0, 3.0)


# ---- V7 ------------------------------------------------------------------------------------------
def v7_config(**values) -> SimConfig:
    return build_config(values={"e4_document_error": 0.0, **values}, physical_at_L=True)


def v7_expected(inst, modes) -> np.ndarray:
    """The MILP's expected monthly loss of the errors each task starts: V_i L~_i e_im at delta(0)."""
    modes = np.asarray(modes, dtype=int)
    e = nominal_errors(inst)[np.arange(inst.n), modes]
    return inst.V.astype(float) * inst.Lt * e


def v7_summary(inst, modes, cfg: SimConfig, seed: int) -> np.ndarray:
    """One replication: the monthly loss by origin task over the measured months, shape (months, n)."""
    res = simulate(inst, modes, cfg, seed=seed, variants=(POLICY,))
    return res.chains["all"].event_cost_origin[res.measured, :inst.n].copy()


MIN_ERRORS = 30              # a task cell is graded only if it expects this many own errors over the run


def v7_expected_errors(inst, modes, months: int) -> np.ndarray:
    """Expected own errors of each task over `months` measured months (all replications together)."""
    modes = np.asarray(modes, dtype=int)
    return inst.V.astype(float) * nominal_errors(inst)[np.arange(inst.n), modes] * months


def z_rows(samples: dict, expected: dict, counts: dict | None = None, family: float = FAMILY_LEVEL,
           min_errors: float = MIN_ERRORS) -> list:
    """The V7 rule. samples: plan -> (N, n) monthly losses; expected: plan -> (n); counts: plan -> (n)
    expected own errors over the run (None: every cell graded).

    Rows: one pooled row per plan (bound 3) and one row per task and plan. A task cell expecting fewer than
    `min_errors` own errors is reported, not graded (ok None). The Bonferroni bound counts the graded cells.
    A graded cell without variance passes only if it equals its expectation.
    """
    graded = {p: (np.ones(np.asarray(e).size, dtype=bool) if counts is None
                  else np.asarray(counts[p], dtype=float) >= min_errors) for p, e in expected.items()}
    cells = max(1, int(sum(g.sum() for g in graded.values())))
    zb = float(norm.ppf(1.0 - family / (2.0 * cells)))
    rows = []
    for plan, X in samples.items():
        X = np.asarray(X, dtype=float)
        exp = np.asarray(expected[plan], dtype=float)
        N = X.shape[0]

        def judge(x, mu, bound):
            m, sd = float(x.mean()), float(x.std(ddof=1)) if x.size > 1 else 0.0
            se = sd / np.sqrt(x.size)
            if se == 0.0:
                ok = bool(np.isclose(m, mu, rtol=1e-12, atol=1e-12))
                return m, se, 0.0 if ok else float("inf"), ok
            z = (m - mu) / se
            return m, se, z, bool(abs(z) <= bound)

        m, se, z, ok = judge(X.sum(axis=1), float(exp.sum()), 3.0)
        rows.append(dict(plan=plan, item="pooled", mean=m, expected=float(exp.sum()), se=se, z=z, bound=3.0, ok=ok,
                         months=N, graded=True))
        for i in range(X.shape[1]):
            m, se, z, ok = judge(X[:, i], float(exp[i]), zb)
            g = bool(graded[plan][i])
            rows.append(dict(plan=plan, item=i, mean=m, expected=float(exp[i]), se=se, z=z, bound=zb,
                             ok=ok if g else None, months=N, graded=g))
    return rows


# ---- V8: the crossflow --------------------------------------------------------------------------
def plan_hash(modes) -> str:
    return hashlib.sha256(np.asarray(modes, dtype=np.int64).tobytes()).hexdigest()[:12]


def planned_load(inst, modes) -> float:
    modes = np.asarray(modes, dtype=int)
    return float(np.sum(inst.V * inst.hours[np.arange(inst.n), modes]) / inst.H)


def crossflow_summary(inst, modes, cfg: SimConfig, seed: int) -> dict:
    """One replication of the crossflow: what the filter and the aggregation bias need (measured months)."""
    res = simulate(inst, modes, cfg, seed=seed, variants=(POLICY,))
    m = res.measured
    p = res.pools[0]
    dpm = p["capacity"].size // res.months
    md = np.repeat(m, dpm)
    rec = res.chains["all"]
    st = {k: res.stats[k][m].sum(axis=0) for k in ("arrivals", "agent_done", "m3_wrong", "m3_caught")}
    parts = (res.fixed + res.opcost + res.wages_regular + res.wages_overtime + res.delay_cost)[m]
    return dict(arrived=float(p["arrived"][md].sum()), capacity=float(p["capacity"][md].sum()),
                delta_days=p["delta"][md].copy(), loss=rec.event_cost[m].copy(), parts=parts.copy(), **st)


def realised(summaries: list, inst, modes) -> dict:
    """Pool the replications of one round."""
    modes = np.asarray(modes, dtype=int)
    tot = lambda k: np.sum([s[k] for s in summaries], axis=0)   # noqa: E731
    u = float(tot("arrived") / tot("capacity"))
    wrong, caught = tot("m3_wrong"), tot("m3_caught")
    q = inst.eH.astype(float)
    rv = inst.rv
    m3 = modes == M3
    if rv.version != "derived":
        raise ValueError("the crossflow filter is defined for the version 2 reviewer")
    denom = float(np.sum(wrong[m3] * (1.0 - np.minimum(1.0, hardness(rv, inst.n)[m3] * q[m3]))))
    delta_hat = float(caught[m3].sum() / denom) if denom > 0 else float("nan")
    catch = float(caught[m3].sum() / wrong[m3].sum()) if wrong[m3].sum() > 0 else float("nan")
    arrivals, done = tot("arrivals"), tot("agent_done")
    m4 = (modes == M4) & (arrivals > 0)
    pi_hat = np.where(m4, done / np.where(arrivals > 0, arrivals, 1.0), np.nan)
    loss = np.concatenate([s["loss"] for s in summaries])
    parts = np.concatenate([s["parts"] for s in summaries])
    cv = float(cvar(loss, inst.alpha))
    return dict(load=u, delta_hat=delta_hat, delta_mean=float(np.concatenate([s["delta_days"] for s in summaries]).mean()),
                catch=catch, pi_hat=pi_hat, expected_loss=float(loss.mean()), cvar_loss=cv,
                fixed=float(parts.mean()), J=float(parts.mean() + loss.mean() + inst.lam * cv), months=int(loss.size))


def predicted(inst, modes, sset) -> dict:
    """The MILP's view of a plan: load, delta, catch rate, expected loss, its CVaR, fixed costs and J."""
    modes = np.asarray(modes, dtype=int)
    ev = evaluate(inst, sset, modes)
    d0 = float(ev["delta"][0])
    m3 = modes == M3
    q = inst.eH.astype(float)
    r = (1.0 - np.minimum(1.0, hardness(inst.rv) * q)) * d0
    w = inst.V * inst.eAI
    catch = float(np.sum(w[m3] * r[m3]) / np.sum(w[m3])) if np.sum(w[m3]) > 0 else float("nan")
    return dict(load=float(ev["rho"][0]), delta=d0, catch=catch, pi=inst.pi.astype(float).copy(),
                expected_loss=float(ev["expected"]), cvar_loss=float(ev["cvar"]), fixed=float(ev["fixed"]),
                J=float(ev["objective"]))


def filter_instance(inst0, modes, meas: dict) -> tuple:
    """The MILP input of the next round: I0 adjusted so that, at this plan, the MILP reproduces the realised
    M4 completion, load and review quality, in that order (M4 hours depend on pi). Returns (instance, notes)."""
    modes = np.asarray(modes, dtype=int)
    notes = {}
    pi = inst0.pi.astype(float).copy()
    have = np.isfinite(meas["pi_hat"])
    pi[have] = meas["pi_hat"][have]
    with_pi = replace(inst0, pi=pi)
    rho0 = planned_load(with_pi, modes)
    u = meas["load"]
    s_pool = inst0.s_pool * rho0 / u if rho0 > 0 and u > 0 else inst0.s_pool     # the MILP load becomes u
    rv = inst0.rv
    if np.isfinite(meas["delta_hat"]):
        shift = (1.0 - meas["delta_hat"]) - float(beta(u, rv))
        b0, bmax = rv.beta0 + shift, rv.beta_max + shift
        clipped = b0 < 0.0 or bmax > 1.0
        rv = replace(rv, beta0=min(max(b0, 0.0), 1.0), beta_max=min(max(bmax, 0.0), 1.0))
        notes.update(beta_shift=shift, clipped=clipped)
    else:
        notes.update(beta_shift=0.0, clipped=False)
    notes.update(s_pool_ratio=s_pool / inst0.s_pool)
    return replace(inst0, s_pool=float(s_pool), rv=rv, pi=pi), notes


def crossflow(inst0, cfg: SimConfig, seeds, runner, q: int = 1000, plan_seed: int = 1, eval_q: int = 10_000,
              eval_seed: int = 2, max_rounds: int = 10, gap: float = 1e-6) -> list:
    """The iterative scheme of Wright & Bauer. runner(inst, modes, cfg, seeds) -> list of crossflow summaries.

    Each record: round, status, the plan and its hash, the number of tasks whose mode changed, the realised
    and predicted quantities, the filter notes, and whether the next plan equals this one (converged).
    """
    records = []
    inst_k, prev = inst0, None
    for k in range(max_rounds):
        sol = milp.solve(inst_k, planning(inst_k, q=q, seed=plan_seed), gap=gap)
        modes = sol["modes"]
        if modes is None:
            records.append(dict(round=k, status=sol["status"], modes=None, converged=False))
            break
        if prev is not None and np.array_equal(modes, prev):
            records[-1]["converged"] = True
            break
        meas = realised(runner(inst0, modes, cfg, seeds), inst0, modes)
        pred = predicted(inst_k, modes, evaluation(inst_k, q=eval_q, seed=eval_seed))
        nxt, notes = filter_instance(inst0, modes, meas)
        records.append(dict(round=k, status=sol["status"], modes=np.asarray(modes), hash=plan_hash(modes),
                            changed=0 if prev is None else int(np.sum(modes != prev)), realised=meas,
                            predicted=pred, notes=notes, converged=False))
        inst_k, prev = nxt, modes
    return records


def aggregation_bias(rec: dict) -> dict:
    """(simulation - MILP) / MILP for the crossflow quantities of one round."""
    r, p = rec["realised"], rec["predicted"]

    def rel(a, b):
        return float((a - b) / b) if b != 0 and np.isfinite(a) and np.isfinite(b) else float("nan")

    pi_dev = rec["realised"]["pi_hat"] - p["pi"]
    return dict(load=rel(r["load"], p["load"]), delta=rel(r["delta_hat"], p["delta"]),
                delta_days=rel(r["delta_mean"], p["delta"]), catch=rel(r["catch"], p["catch"]),
                pi_max_abs=float(np.nanmax(np.abs(pi_dev))) if np.isfinite(pi_dev).any() else float("nan"),
                expected_loss=rel(r["expected_loss"], p["expected_loss"]), cvar_loss=rel(r["cvar_loss"], p["cvar_loss"]),
                fixed=rel(r["fixed"], p["fixed"]), J=rel(r["J"], p["J"]))


# ---- V10 ------------------------------------------------------------------------------------------
def j_summary(inst, modes, cfg: SimConfig, seed: int, scenario: Scenario | None = None) -> dict:
    """One replication for V10: monthly C_n and Lambda_n over the measured months."""
    res = simulate(inst, modes, cfg, scenario, seed=seed)
    m = res.measured
    return dict(C=res.total("all")[m].copy(), L=(res.total("all") - res.total("none"))[m].copy())


def j_pooled(C_reps, L_reps, lam: float, alpha: float) -> float:
    C, L = np.concatenate(C_reps), np.concatenate(L_reps)
    return float(C.mean() + lam * cvar(L, alpha))


def bootstrap_halfwidth(C_reps, L_reps, lam: float, alpha: float, R_list, B: int = 2000, seed: int = 0) -> list:
    """The 95% percentile interval of J_sim by resampling replications, for the first R replications."""
    rng = np.random.default_rng(seed)
    out = []
    for R in R_list:
        Cs, Ls = list(C_reps[:R]), list(L_reps[:R])
        J = j_pooled(Cs, Ls, lam, alpha)
        boot = np.empty(B)
        for b in range(B):
            idx = rng.integers(0, R, R)
            boot[b] = j_pooled([Cs[i] for i in idx], [Ls[i] for i in idx], lam, alpha)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out.append(dict(R=int(R), J=J, lo=float(lo), hi=float(hi), half=float((hi - lo) / 2.0),
                        rel_half=float((hi - lo) / 2.0 / abs(J)) if J else float("nan")))
    return out


# ---- V13 ------------------------------------------------------------------------------------------
def physical_tasks(inst) -> list:
    return [t for t in inst.task_ids if t in EFFECTS]


def v13_variants(inst) -> tuple:
    return (ERROR_FREE, *[Variant(t, keep=[t], propagate=False) for t in physical_tasks(inst)])


def v13_summary(inst, modes, cfg: SimConfig, seed: int) -> dict:
    """One replication: for each physical task, the cost its own errors add (base basis), their number, and
    the cost they add under the L basis (ADR 0021)."""
    res = simulate(inst, modes, cfg, seed=seed, variants=v13_variants(inst))
    m = res.measured
    base = res.total("none")[m].sum()
    base_L = res.total("none", "L")[m].sum()
    out = {}
    for t in physical_tasks(inst):
        i = inst.task_ids.index(t)
        out[t] = (float(res.total(t)[m].sum() - base), float(res.chains[t].event_count_task[m, i].sum()),
                  float(res.total(t, "L")[m].sum() - base_L))
    return out


def _per_error(cost: np.ndarray, errs: np.ndarray) -> tuple[float, float]:
    """The pooled cost per error and the half-width of its 95% t-interval over replications."""
    per = cost / np.where(errs > 0, errs, np.nan)
    est = float(cost.sum() / errs.sum()) if errs.sum() > 0 else float("nan")
    R = int(np.isfinite(per).sum())
    half = float(student_t.ppf(0.975, R - 1) * np.nanstd(per, ddof=1) / np.sqrt(R)) if R > 1 else float("nan")
    return est, half


def commensurability(summaries: list, inst) -> list:
    """Cost per error against L_i, with a 95% t-interval over replications; flagged outside [1/3, 3].

    The flag is read on the base basis, as fixed before the run. The ratio under the L basis (the upper bound,
    ADR 0021) is reported beside it when the summaries carry it.
    """
    rows = []
    for t in physical_tasks(inst):
        i = inst.task_ids.index(t)
        cost = np.array([s[t][0] for s in summaries])
        errs = np.array([s[t][1] for s in summaries])
        est, half = _per_error(cost, errs)
        L = float(inst.L[i])
        ratio = est / L if L > 0 else float("nan")
        r = dict(task=t, mechanism=EFFECTS[t][0], cost_per_error=est, half=half, L=L, ratio=ratio,
                 ratio_lo=(est - half) / L, ratio_hi=(est + half) / L, errors=float(errs.sum()),
                 flag=not (COMMENSURATE[0] <= ratio <= COMMENSURATE[1]))
        if all(len(s[t]) > 2 for s in summaries):
            est_L, half_L = _per_error(np.array([s[t][2] for s in summaries]), errs)
            r.update(ratio_L=est_L / L, ratio_L_lo=(est_L - half_L) / L, ratio_L_hi=(est_L + half_L) / L)
        rows.append(r)
    return rows


def mser5(series, batch: int = 5, end: int = 5) -> dict:
    """MSER-5 truncation point of a series (Hoad, Robinson & Davies 2010, author's version, pp. 7-8; after
    White 1997).

    The series is cut into b = floor(n / batch) batch means Z_1..Z_b (a remainder at the end is dropped). For
    each candidate d, MSER(d) = sum_{i>d} (Z_i - mean(Z_{d+1..b}))^2 / (b - d)^2; the last `end` batches are
    not candidates. d* is the first minimiser. A d* beyond b / 2 is rejected: the series is too short for a
    valid truncation point. Returns the truncation point in observations (batch x d*), d*, b and whether it is
    valid.
    """
    x = np.asarray(series, dtype=float)
    b = x.size // batch
    if b < 2 * end + 2:
        raise ValueError("series too short for MSER-5")
    Z = x[: b * batch].reshape(b, batch).mean(axis=1)
    cand = np.arange(b - end)
    stat = np.empty(cand.size)
    for d in cand:
        rest = Z[d:]
        stat[d] = np.sum((rest - rest.mean()) ** 2) / (b - d) ** 2
    d_star = int(np.argmin(stat))
    d_half = int(np.argmin(stat[: b // 2 + 1]))          # diagnostic: the minimiser over the first half
    return dict(truncation=batch * d_star, d=d_star, batches=b, valid=bool(d_star <= b / 2), stat=stat,
                d_half=d_half)


def warmup_series(inst, modes, cfg: SimConfig, seed: int) -> dict:
    """One replication for the warm-up check (R3): daily realised pool load, usable stock at E1, E2 and E3
    (summed over families), the pipeline (goods in transit and receipts held at gates, all echelons) and
    E1's backorders, from day 0 (the warm-up included)."""
    days = []

    def observe(t, chains, layer, engine):
        ch = chains["all"]
        usable = np.maximum(ch.on_hand, 0.0).sum(axis=1)
        days.append((float(usable[0]), float(usable[1]), float(usable[2]), float(ch.pipeline_units(t)),
                     float(ch.backlog_e1.sum())))

    res = simulate(inst, modes, cfg, seed=seed, variants=(POLICY,), observer=observe)
    arr = np.asarray(days)
    return dict(rho=np.asarray(res.pools[0]["rho"], dtype=float), stock_E1=arr[:, 0], stock_E2=arr[:, 1],
                stock_E3=arr[:, 2], pipeline=arr[:, 3], backorders_E1=arr[:, 4])
