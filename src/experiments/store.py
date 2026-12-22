"""The Stage 9 store (ADR 0022, decision 13; the experimental design in online supplement S4).

    <root>/raw/<layer>/<cell key>/<policy>__<scenario>.npz   replications stacked (R, ...), written atomically
    <root>/raw/plans/*.json                                  the plan cache (experiments.plans.PlanCache)
    <root>/cells-<layer>.csv                                 one row per group: status, failure, hashes, timing
    <root>/manifest.csv                                      SHA-256 of every raw file

`raw/` is git-ignored (the runner regenerates it deterministically); the cell rows and the manifest are kept.
A group is done when its row says "done" and its file exists with the recorded hash.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
from pathlib import Path

import numpy as np

ROW_FIELDS = ["layer", "label", "cell", "arm", "policy", "scenario", "surge", "status", "failure", "error", "R",
              "seed_first", "seed_last", "plan_instance", "plan_hash", "plan_status", "plan_gap", "planned_load",
              "over_capacity", "sim_instance", "config", "invalid_reps", "seconds_plan", "seconds_sim", "file",
              "sha256", "commit", "python", "numpy", "scipy", "highs"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scenario_tag(name: str, surge: bool) -> str:
    return name if surge or name != "regime" else "regime-nosurge"


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.raw = self.root / "raw"
        self._done: dict[str, set] = {}

    # ---- paths
    def group_path(self, layer: str, cell_key: str, policy: str, scenario: str, surge: bool) -> Path:
        return self.raw / layer / cell_key / f"{policy}__{scenario_tag(scenario, surge)}.npz"

    def rows_path(self, layer: str) -> Path:
        return self.root / f"cells-{layer}.csv"

    # ---- rows
    def rows(self, layer: str) -> list[dict]:
        p = self.rows_path(layer)
        if not p.exists():
            return []
        with open(p, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def done(self, layer: str) -> set:
        """(cell, policy, scenario tag) of the finished groups whose file matches its hash."""
        if layer not in self._done:
            ok = set()
            for r in self.rows(layer):
                if r["status"] in ("done", "failed"):
                    if r["status"] == "done" and r.get("file"):      # plan-level rows have no file
                        f = self.root / r["file"]
                        if not f.is_file() or sha256(f) != r["sha256"]:
                            continue
                    ok.add((r["cell"], r["policy"], r["scenario"]))
            self._done[layer] = ok
        return self._done[layer]

    def add_row(self, layer: str, row: dict) -> None:
        p = self.rows_path(layer)
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        with open(p, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ROW_FIELDS, extrasaction="ignore", lineterminator="\n")
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in ROW_FIELDS})
        self.done(layer).add((row["cell"], row["policy"], row["scenario"]))

    # ---- arrays
    def write_group(self, path: Path, arrays: dict) -> str:
        """Write the stacked replications atomically; return the file's SHA-256 and add it to the manifest."""
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(buf.getvalue())
        os.replace(tmp, path)
        digest = sha256(path)
        man = self.root / "manifest.csv"
        new = not man.exists()
        with open(man, "a", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(["file", "sha256", "bytes"])
            w.writerow([path.relative_to(self.root).as_posix(), digest, path.stat().st_size])
        return digest

    def load_group(self, path: Path) -> dict:
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
