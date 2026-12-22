"""ADR 0023, decision 2: the Stage 10 reproducibility finding and its correction, on a constructed case.

The analysis frozen on 2026-11-21 looped over a *set* of arm names in `analysis.boundary` and `analysis.rq2`. The
iteration order of a set of strings follows Python's per-process string hash (PYTHONHASHSEED), so the ROW ORDER of the
two tables changed from one run to the next while their CONTENT could not. Before the correction, this test (then
requiring more than one order) showed exactly that: across the eight hash seeds the rows were identical and the arm
order varied. The authors chose to correct it (option B, 2026-11-28): the loops now run over the sorted arms, as
`rq1` does. Known answer now: for every hash seed, one row order (the sorted arms) and the same content.
Synthetic only; no calibrated value.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np
from experiments import analysis

rng = np.random.default_rng(20261128)
pts = []
for arm in ("opus", "gemini", "luna"):
    for k in range(12):
        r = dict(arm=arm, infeasible=False, rho=k / 11, S8=float(rng.uniform(1, 2)), S8c=float(rng.uniform(1, 2)),
                 modes_differ_8_8c=(k % 3 == 0))
        for b in analysis.BASES:
            r[f"G_{b}"] = float(rng.uniform(0.02, 0.05))
            r[f"G_{b}_lo"], r[f"G_{b}_hi"] = 0.02, 0.05
            r[f"J_P8_{b}"] = 100.0
            r[f"J_P6_{b}"] = float(100 + rng.uniform(1, 5))
            for abl in analysis.ABLATIONS:
                r[f"J_{abl}_{b}"] = float(100 + rng.uniform(0, 5))
        pts.append(r)
out = {"_points": {"main": pts}, "boundary": [], "rq2": []}
analysis.boundary(out)
analysis.rq2(out)
print(json.dumps({k: out[k] for k in ("boundary", "rq2")}))
"""


def run_with_hash_seed(seed: int) -> dict:
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONIOENCODING="utf-8")
    res = subprocess.run([sys.executable, "-c", CHILD, str(ROOT / "src")], capture_output=True, text=True, env=env,
                         check=True)
    return json.loads(res.stdout)


def canon(rows: list) -> list:
    return sorted(json.dumps(r, sort_keys=True) for r in rows)


def test_row_order_and_content_do_not_depend_on_the_hash_seed():
    runs = [run_with_hash_seed(s) for s in range(8)]
    for name in ("boundary", "rq2"):
        contents = {tuple(canon(r[name])) for r in runs}
        orders = {tuple(dict.fromkeys(x["arm"] for x in r[name])) for r in runs}
        assert len(contents) == 1, f"{name}: the content changed with the hash seed"
        assert orders == {("gemini", "luna", "opus")}, f"{name}: the arm order is not the sorted one: {orders}"
        texts = {json.dumps(r[name]) for r in runs}
        assert len(texts) == 1, f"{name}: the tables differ between hash seeds"
