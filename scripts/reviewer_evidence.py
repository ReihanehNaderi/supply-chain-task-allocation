"""Compare the two reviewer specifications of M3 with every measured catch and override rate.

ADR 0015 amendment 1 makes the derived reviewer (version 2) the main model and keeps the global
reviewer (version 1) as the robustness case. This script puts both next to the evidence.

Rules (written on 2026-11-18, before the script was first run):

1. Completeness. Every r0 and o row of data/raw/stage6-sources.csv appears, whatever its role.
   Ineligible rows are listed as excluded, with the reason given in the extraction record.
2. Regime of each row:
   - human-check: a person checking data against the source, with no AI (Barchard et al. 2020).
     Version 2 applies with deference beta = 0;
   - sc-override: a supply chain worker overriding an algorithm's output (grade S o rows).
     Version 2 applies with beta0;
   - ai-review: a person reviewing AI or decision-support output in another setting.
3. The reviewer's own error q (version 2):
   - sc-override rows: q = e^H of the task's decision type in stage6-parameters.csv, mapped
     once here: Imdahl and Zhao (replenishment quantities) -> quantity; Sun (box-size choice) ->
     selection; Fildes (forecast adjustment) -> forecast;
   - human-check rows: q = the per-field keying error, rule 3 of ADR 0019 on the eligible
     calibration eH_entry rows (the unit of Barchard's catch rate is a planted field error);
   - ai-review rows: the unaided error of the reviewers in that setting was not extracted, so no
     prediction is made.
4. Predictions.
   - Version 1: r = r0_robustness, o = o_robustness (base, low, high of stage6-parameters.csv).
   - Version 2:
     - o = q (1 - beta);
     - r = (1 - min(1, m q)) (1 - beta);
     - base at the base values;
     - the range takes the extremes of q, m and beta together. beta runs over beta0 low-high
       (0 for human-check).
5. Agreement (the same rule for both versions):
   - a point is "inside" or "outside" (below or above) the predicted range;
   - a lower bound is "compatible" if the predicted high reaches it;
   - an upper bound is "compatible" if the predicted low is under it.
6. In-sample flags.
   - Version 1: the row is one of the value_ids of r0_robustness or o_robustness.
   - Version 2:
     - "same study" if the row comes from a study that set beta0 or m (same Zotero key);
     - "q anchor" if the assumption that sets its q names the row.

Amended after the first run (2026-11-18). The agreement rule and every prediction are unchanged.
Two descriptive additions:
- a distance column, which says how far a miss lies from the predicted range (0 when the row
  agrees);
- a summary by regime. The two versions are predicted on different rows, so one overall count
  would compare different things.

Outputs (data/calibrated_params/):
  stage6-reviewer-evidence.csv   one row per extracted r0 or o value: measured, version 1, version 2
  stage6-reviewer-by-type.csv    version 2 review quality of AI output by decision type, at normal load

Usage (from the project root):
    python scripts/reviewer_evidence.py           # write the outputs and print the summary
    python scripts/reviewer_evidence.py --check   # rebuild in memory, compare, exit 1 on a difference
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_stage6_params as B  # noqa: E402  (shared helpers: rule3, pts, read, fmt, render)

OUT_EVIDENCE = B.CAL / "stage6-reviewer-evidence.csv"
OUT_BY_TYPE = B.CAL / "stage6-reviewer-by-type.csv"
PARAMS = B.CAL / "stage6-parameters.csv"

HUMAN_CHECK_SOURCES = ("Barchard et al. 2020",)
Q_TYPE = {"Imdahl": "quantity", "Zhao": "quantity", "Sun": "selection", "Fildes": "forecast"}  # rule 3

EV_FIELDS = ["value_id", "symbol", "source", "setting", "grade", "role", "regime", "measured", "bound",
             "q_basis", "q_base", "q_low", "q_high", "v1_base", "v1_low", "v1_high", "v1_in_sample",
             "v1_agreement", "v1_distance", "v2_base", "v2_low", "v2_high", "v2_in_sample", "v2_agreement",
             "v2_distance", "note"]
TYPE_FIELDS = ["decision_type", "q_base", "q_low", "q_high", "q_provenance", "r_base", "r_low", "r_high",
               "o_base", "o_low", "o_high", "r_check_base", "note"]


def param(P, name, scope):
    row = next(r for r in P if r["param"] == name and r["scope"] == scope)
    return float(row["base"]), float(row["low"]), float(row["high"]), row


def ids_in(anchor: str) -> set[str]:
    """Value ids named in an anchor text, with ranges such as 'V006-V007' expanded."""
    out = set()
    for a, b in re.findall(r"V(\d{3})(?:\s*-\s*V(\d{3}))?", anchor):
        lo, hi = int(a), int(b or a)
        out |= {f"V{i:03d}" for i in range(lo, hi + 1)}
    return out


def agreement(measured: float, bound: str, lo: float, hi: float) -> str:
    if bound == "lower":
        return "compatible" if hi >= measured else "incompatible: predicted high below the lower bound"
    if bound == "upper":
        return "compatible" if lo <= measured else "incompatible: predicted low above the upper bound"
    if measured < lo:
        return "outside: below"
    if measured > hi:
        return "outside: above"
    return "inside"


def distance(measured: float, bound: str, lo: float, hi: float) -> float:
    """How far a miss lies from the predicted range; 0 when the row agrees."""
    below = lo - measured if bound != "lower" else 0.0
    above = measured - hi if bound != "upper" else 0.0
    return max(0.0, below, above)


def r_of(q, m, beta):
    return (1 - min(1.0, m * q)) * (1 - beta)


def build():
    src = B.read(B.SOURCES)
    P = B.read(PARAMS)
    asm = {r["id"]: r for r in B.read(B.ASSUMPTIONS)}
    b0, b0_lo, b0_hi, b0_row = param(P, "beta0", "reviewer")
    m, m_lo, m_hi, m_row = param(P, "m", "reviewer")
    r1, r1_lo, r1_hi, r1_row = param(P, "r0_robustness", "pre-specified reviewer")
    o1, o1_lo, o1_hi, o1_row = param(P, "o_robustness", "pre-specified reviewer")
    v1_ids = set(r1_row["value_ids"].split()) | set(o1_row["value_ids"].split())
    by_id = {r["value_id"]: r for r in src}
    v2_ids = set(b0_row["value_ids"].split()) | set(m_row["value_ids"].split())
    v2_keys = {by_id[v]["zotero_key"] for v in v2_ids if v in by_id and by_id[v]["zotero_key"]}

    eh = {r["scope"]: r for r in P if r["param"] == "eH" and r["scope_type"] == "decision_type"}
    entry = [r for r in src if r["symbol"] == "eH_entry" and r["eligible"].startswith("yes")
             and r["role"] == "calibration"]
    qf = B.rule3(B.pts(entry)[0], prob=True)

    E = []
    for r in src:
        if r["symbol"] not in ("r0", "o"):
            continue
        row = {k: "" for k in EV_FIELDS}
        row.update(value_id=r["value_id"], symbol=r["symbol"], source=r["source"], setting=r["setting"],
                   grade=r["grade"], role=r["role"], bound=r["bound"])
        if not r["eligible"].startswith("yes"):
            row.update(regime="excluded", note=r["eligible"])
            E.append(row)
            continue
        v = float(r["value"])
        row["measured"] = B.fmt(v)
        if r["source"].startswith(HUMAN_CHECK_SOURCES):
            regime = "human-check"
        elif r["grade"] == "S" and r["symbol"] == "o":
            regime = "sc-override"
        else:
            regime = "ai-review"
        row["regime"] = regime

        # version 1
        lo1, b1, hi1 = (r1_lo, r1, r1_hi) if r["symbol"] == "r0" else (o1_lo, o1, o1_hi)
        row.update(v1_base=B.fmt(b1), v1_low=B.fmt(lo1), v1_high=B.fmt(hi1),
                   v1_in_sample="yes" if r["value_id"] in v1_ids else "no",
                   v1_agreement=agreement(v, r["bound"], lo1, hi1),
                   v1_distance=B.fmt(distance(v, r["bound"], lo1, hi1)))

        # version 2
        flags = []
        if r["zotero_key"] and r["zotero_key"] in v2_keys:
            flags.append("same study as beta0 or m")
        if regime == "ai-review":
            row.update(q_basis="not extracted: the unaided error of these reviewers",
                       v2_agreement="no prediction")
        else:
            if regime == "human-check":
                qb, ql, qh = qf["base"], qf["low"], qf["high"]
                row["q_basis"] = "per-field keying error (rule 3 on " + " ".join(qf["vids"]) + ")"
                betas = (0.0, 0.0, 0.0)
            else:
                dt = next(t for k, t in Q_TYPE.items() if r["source"].startswith(k))
                e = eh[dt]
                qb, ql, qh = float(e["base"]), float(e["low"]), float(e["high"])
                row["q_basis"] = f"e^H {dt} ({e['provenance']}: {e['value_ids']})"
                for vid in e["value_ids"].split():
                    if vid in asm and r["value_id"] in ids_in(asm[vid]["anchor"] + " " + asm[vid]["reasoning"]):
                        flags.append(f"q anchor {vid} names this row")
                betas = (b0, b0_lo, b0_hi)
            row.update(q_base=B.fmt(qb), q_low=B.fmt(ql), q_high=B.fmt(qh))
            if r["symbol"] == "o":
                b2, lo2, hi2 = qb * (1 - betas[0]), ql * (1 - betas[2]), qh * (1 - betas[1])
            else:
                b2 = r_of(qb, m, betas[0])
                lo2, hi2 = r_of(qh, m_hi, betas[2]), r_of(ql, m_lo, betas[1])
            row.update(v2_base=B.fmt(b2), v2_low=B.fmt(lo2), v2_high=B.fmt(hi2),
                       v2_agreement=agreement(v, r["bound"], lo2, hi2),
                       v2_distance=B.fmt(distance(v, r["bound"], lo2, hi2)))
        row["v2_in_sample"] = "; ".join(flags) if flags else "no"
        E.append(row)

    T = []
    for dt in sorted(eh):
        e = eh[dt]
        qb, ql, qh = float(e["base"]), float(e["low"]), float(e["high"])
        T.append(dict(decision_type=dt, q_base=B.fmt(qb), q_low=B.fmt(ql), q_high=B.fmt(qh),
                      q_provenance=e["provenance"],
                      r_base=B.fmt(r_of(qb, m, b0)), r_low=B.fmt(r_of(qh, m_hi, b0_hi)),
                      r_high=B.fmt(r_of(ql, m_lo, b0_lo)),
                      o_base=B.fmt(qb * (1 - b0)), o_low=B.fmt(ql * (1 - b0_hi)), o_high=B.fmt(qh * (1 - b0_lo)),
                      r_check_base=B.fmt(r_of(qb, m, 0.0)),
                      note="normal load (beta = beta0); r_check_base is the same reviewer with no AI (beta = 0)"))
    return E, T


def summary(E, T) -> str:
    lines = []
    for regime in ("human-check", "sc-override", "ai-review"):
        rows = [e for e in E if e["regime"] == regime]
        for ver in ("v1", "v2"):
            pred = [e for e in rows if e[f"{ver}_agreement"] != "no prediction"]
            if not pred:
                lines.append(f"{regime:12s} {ver}: no prediction ({len(rows)} rows)")
                continue
            ok = sum(e[f"{ver}_agreement"] in ("inside", "compatible") for e in pred)
            ins = sum(e[f"{ver}_in_sample"] != "no" for e in pred)
            worst = max(float(e[f"{ver}_distance"]) for e in pred)
            lines.append(f"{regime:12s} {ver}: {ok} of {len(pred)} agree; {ins} in sample; "
                         f"largest miss {worst:.3g}")
    rb = [float(t["r_base"]) for t in T]
    lines.append(f"v2 AI-review catch rate by decision type at base: {min(rb):.3f}-{max(rb):.3f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    E, T = build()
    outs = {OUT_EVIDENCE: B.render(E, EV_FIELDS), OUT_BY_TYPE: B.render(T, TYPE_FIELDS)}
    if args.check:
        bad = [p for p, txt in outs.items()
               if not p.exists() or p.read_text(encoding="utf-8").replace("\r\n", "\n") != txt]
        for p in bad:
            print("DIFFERS:", p)
        print("check:", "OK" if not bad else f"{len(bad)} file(s) differ")
        return 1 if bad else 0
    for p, txt in outs.items():
        p.write_text(txt, encoding="utf-8", newline="")
    print(f"{len(E)} evidence rows, {len(T)} decision types")
    print(summary(E, T))
    return 0


if __name__ == "__main__":
    sys.exit(main())
