"""Blinded status of a Stage 9 store (ADR 0022, decisions 12-14): counts, failure classes and timing from the
cell rows only. It never opens a replication file and never reads a cost, a J or a mode.

- status(root): per layer, groups done and failed by class, over-capacity flags, invalid replications,
  seconds of simulation per replication and seconds per plan;
- projection(timing, R): the machine time of every Step 5 layer at the given R values, from the measured
  seconds per replication of the same layer (or of its pilot or liveness counterpart);
- audit(root, R_by_key): the integrity of a finished store against the design (Step 5's close).
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

from . import design

READ = ("layer", "cell", "policy", "scenario", "status", "failure", "R", "over_capacity", "invalid_reps",
        "seconds_sim", "seconds_plan", "plan_instance")
RKEY_OF_LAYER = {"A": "A", "B": "B", "C": "C", "grids": "C", "oat": "C", "sensitivity": "A", "added": "A",
                 "robust-v1-A": "A", "robust-gamma-A": "A", "robust-v1-C": "C", "robust-gamma-C": "C"}
STEP5 = ("A", "B", "C", "grids", "robust-v1-A", "robust-v1-C", "robust-gamma-A", "robust-gamma-C", "sensitivity",
         "oat", "added")


def _rows(root: Path) -> dict:
    """The last row of every group, per layer, with only the blinded columns."""
    out = defaultdict(dict)
    for f in sorted(Path(root).glob("cells-*.csv")):
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                out[r["layer"]][(r["cell"], r["policy"], r["scenario"])] = {k: r.get(k, "") for k in READ}
    return out


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def status(root) -> list:
    rows = []
    for layer, groups in sorted(_rows(root).items()):
        rs = list(groups.values())
        done = [r for r in rs if r["status"] == "done"]
        fails = Counter(r["failure"] for r in rs if r["status"] == "failed")
        reps = sum(_f(r["R"]) for r in done if r["scenario"] != "")
        sim = sum(_f(r["seconds_sim"]) for r in done)
        plans = {(r["plan_instance"], r["policy"]): _f(r["seconds_plan"]) for r in rs if r["seconds_plan"]}
        rows.append(dict(layer=layer, groups=len(rs), done=len(done), failed=sum(fails.values()),
                         failures=";".join(f"{k}={v}" for k, v in sorted(fails.items())),
                         over_capacity=sum(1 for r in done if r["over_capacity"] == "True"),
                         nonfinite_groups=sum(1 for r in done if r["failure"] == "nonfinite"),
                         invalid_reps=int(sum(_f(r["invalid_reps"]) for r in done)),
                         replications=int(reps), sec_per_rep=round(sim / reps, 3) if reps else "",
                         plans=len(plans), sec_per_plan=round(sum(plans.values()) / len(plans), 2) if plans else ""))
    return rows


def projection(timing: dict, R: dict, workers: int = 6, arms=design.LLM_ARMS) -> list:
    """timing: {layer: seconds per replication on one worker}; R: {"A": .., "B": .., "C": ..}."""
    out = []
    for layer in STEP5:
        base = layer if not layer.startswith("robust") else ("robustness", layer)
        cs = [c for c in design.cells("robustness", arms) if c.layer == layer] if isinstance(base, tuple) \
            else design.cells(layer, arms)
        groups = design.count_groups(cs)["groups"]
        r = int(R[RKEY_OF_LAYER[layer]])
        sec = timing.get(layer)
        reps = groups * r
        out.append(dict(layer=layer, groups=groups, R=r, replications=reps, sec_per_rep=sec,
                        hours=round(reps * sec / workers / 3600, 1) if sec else ""))
    return out


AUDIT = READ + ("seed_first", "seed_last", "file", "sha256", "plan_hash", "plan_status", "commit", "python",
                "numpy", "scipy", "highs")
PROVENANCE = ("commit", "python", "numpy", "scipy", "highs")


def audit(root, R_by_key: dict, R_pilot: int = 20, cells=None, arms=design.LLM_ARMS) -> dict:
    """Blinded integrity check of a finished store (ADR 0022, decisions 11-13), against the design.

    For every group the design defines (every layer, or `cells`):
    - a row exists, and its last row is done, or failed with a class;
    - a done group's file exists, and its SHA-256 equals the row's and the manifest's last entry for it, as
      does its size;
    - its R and seed range are those of its replication key (the pilot layers: R_pilot);
    - a plan-level row carries a plan hash.
    Also counted: rows the design does not define, groups written more than once, files whose manifest
    entries disagree (a recomputed group that came out different), raw files no row names, and the
    provenance values of the done rows. The files' bytes are hashed; no file is ever opened.
    """
    from .store import scenario_tag, sha256
    root = Path(root)
    if cells is None:
        cells = [c for name in design.PRESPECIFIED for c in design.cells(name, arms)]
    expected = {}
    for c in cells:
        R = None if c.plan_level else (R_pilot if c.layer.startswith("pilot") else int(R_by_key[c.rkey]))
        tags = [""] if c.plan_level else [scenario_tag(s, surge) for s, surge in c.scenarios]
        for pol in c.policies:
            for tag in tags:
                expected[(c.layer, c.key(), pol, tag)] = R
    rows, writes = {}, Counter()
    for f in sorted(root.glob("cells-*.csv")):
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                k = (r["layer"], r["cell"], r["policy"], r["scenario"])
                rows[k] = {c: r.get(c, "") for c in AUDIT}
                writes[k] += 1
    manifest, hashes, n_manifest = {}, defaultdict(set), 0
    if (root / "manifest.csv").exists():
        with open(root / "manifest.csv", encoding="utf-8", newline="") as fh:
            for m in csv.DictReader(fh):
                manifest[m["file"]] = m
                hashes[m["file"]].add(m["sha256"])
                n_manifest += 1
    per, problems, named, prov = defaultdict(Counter), [], set(), defaultdict(Counter)
    for k, R in expected.items():
        p = per[k[0]]
        p["groups"] += 1
        r = rows.get(k)
        if r is None:
            p["missing"] += 1
            problems.append(("missing", k))
            continue
        if r["status"] == "failed":
            p["failed"] += 1
            if not r["failure"]:
                p["bad"] += 1
                problems.append(("failed without a class", k))
            continue
        if r["status"] != "done":
            p["bad"] += 1
            problems.append((f"status {r['status']!r}", k))
            continue
        p["done"] += 1
        for name in PROVENANCE:
            prov[name][r[name]] += 1
        bad = []
        if R is None:
            if not r["plan_hash"]:
                bad.append("no plan hash")
        else:
            p["replications"] += R
            if r["R"] != str(R) or r["seed_first"] != str(design.SEED0) or r["seed_last"] != str(design.SEED0 + R - 1):
                bad.append("R or seeds")
            f = root / r["file"]
            named.add(r["file"])
            if not f.is_file():
                bad.append("file missing")
            else:
                h, size, m = sha256(f), f.stat().st_size, manifest.get(r["file"])
                p["bytes"] += size
                if h != r["sha256"]:
                    bad.append("row hash")
                if m is None or m["sha256"] != h or int(m["bytes"]) != size:
                    bad.append("manifest")
        if bad:
            p["bad"] += 1
            problems.append((";".join(bad), k))
    raw = root / "raw"
    files = [x for x in raw.rglob("*") if x.is_file()] if raw.exists() else []
    plans = [x for x in files if x.relative_to(raw).parts[0] == "plans"]
    orphans = [x for x in files if x.relative_to(raw).parts[0] != "plans"
               and x.relative_to(root).as_posix() not in named]
    layers = [dict(layer=layer, groups=c["groups"], done=c["done"], failed=c["failed"], missing=c["missing"],
                   bad=c["bad"], replications=c["replications"], megabytes=round(c["bytes"] / 2**20, 1))
              for layer, c in sorted(per.items())]
    return dict(layers=layers, n_problems=len(problems), problems=problems[:50],
                extra_rows=sum(1 for k in rows if k not in expected),
                rewritten=sum(1 for k in expected if writes[k] > 1),
                manifest_rows=n_manifest, manifest_changed=sum(1 for hs in hashes.values() if len(hs) > 1),
                orphans=len(orphans), plans=len(plans), plan_megabytes=round(sum(x.stat().st_size for x in plans) / 2**20, 1),
                provenance={name: dict(prov[name]) for name in PROVENANCE})
