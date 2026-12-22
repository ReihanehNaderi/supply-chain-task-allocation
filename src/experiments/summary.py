"""One replication's record (ADR 0022, decisions 1, 3 and 12; ADR 0021, decision 11): what the analysis
needs from a simulated run, under both cost bases, from `simulation.metrics` only.

The monthly C_t and Lambda_t are kept whole (float64), because J_sim pools months and replications and the
CVaR needs the months. The other measures are per replication. `valid` is False if a cost or loss is not
finite; measures that are undefined by construction (a task without pool cases, M4 completion of a task not
in M4, episode months at baseline) are NaN and do not make a replication invalid.
"""

from __future__ import annotations

import numpy as np

from simulation import metrics


def summarise(res) -> dict:
    out = {}
    for basis in ("base", "L"):
        out[f"C_{basis}"] = metrics.total_cost(res, basis=basis).astype(np.float64)
        out[f"Lam_{basis}"] = metrics.loss(res, basis=basis).astype(np.float64)
    out["fill"] = np.float64(metrics.fill_rate(res))
    om, eb = metrics.omega(res), metrics.error_bullwhip(res)
    out["omega2"], out["omega4"] = om["omega2"], om["omega4"]
    out["eb_omega2"], out["eb_omega4"] = eb["omega2"], eb["omega4"]
    out["truncation"] = metrics.truncation_share(res)
    out["utilisation"] = np.asarray(metrics.utilisation(res), dtype=np.float64)
    ph = metrics.pool_hours(res)
    out["hours_regular"], out["hours_overtime"] = np.float64(ph["regular"]), np.float64(ph["overtime"])
    d = metrics.delays(res)
    out["delay_mean"], out["delay_p95"] = d["mean"], d["p95"]
    out["escalated"] = metrics.per_task(res, "escalated")
    out["arrivals"] = metrics.per_task(res, "arrivals")
    rq = metrics.review_quality(res)
    out["rq_normal"] = np.array([rq["normal"][k] for k in ("delta", "catch", "override")])
    out["rq_episode"] = np.array([rq["episode"][k] for k in ("delta", "catch", "override")])
    out["m4_completion"] = metrics.m4_realised(res)["completion"]
    ev = metrics.event_stats(res)
    out["event_count"], out["event_cost"] = ev["count"], ev["cost"]
    core = [out[k] for k in ("C_base", "C_L", "Lam_base", "Lam_L")]
    out["valid"] = np.bool_(all(np.isfinite(a).all() for a in core))
    return out


def stack(records: list[dict]) -> dict:
    """Replications stacked on a first axis, in seed order."""
    keys = records[0].keys()
    return {k: np.stack([np.asarray(r[k]) for r in records]) for k in keys}
