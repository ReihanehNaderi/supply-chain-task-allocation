"""Build every Stage 5 instance file (ADR 0018 decision 6; the measurement design in online supplement S3).

Writes data/instances/<block>.jsonl and data/instances/manifest.json (counts per variant, the
seed, the SHA-256 of each file, the A1 pool counts). Three flags are fixed here, before any call:
- `pilot`: 10 % of each block (by a hash of the instance id; whole threads and whole A2 cases
  move together);
- `repeat`: the subset that is run twice more to measure run-to-run consistency (about 1,000
  instances);
- `agent`: the instances that are also run as M4 agent episodes (200 A5 promise, 200 A3 domestic).

Usage (from the project root):
    python scripts/build_stage5_instances.py [--seed 20261022]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from instances import a1_ebti, a2_cn, a3_match, a4_order, a5_promise, a6_replenish, a7_select, a8_policy, threads  # noqa: E402
from instances.common import write_jsonl  # noqa: E402

OUT = REPO / "data" / "instances"
N_THREADS = 300
N_AGENT = 200


def bucket(key: str, mod: int) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % mod


def flag(records: list[dict]) -> None:
    for r in records:
        group = r.get("thread_id") or r["instance_id"].rsplit("-", 1)[0] if r["archetype"] == "A2" else \
            (r.get("thread_id") or r["instance_id"])
        r["pilot"] = bucket("pilot:" + group, 10) == 0
        r["repeat"] = r["archetype"] != "A2" and bucket("repeat:" + r["instance_id"], 100) < 21
        r["agent"] = False
    for archetype, variant in (("A5", "promise"), ("A3", "domestic")):
        pool = sorted((r for r in records if r["archetype"] == archetype and r["variant"] == variant),
                      key=lambda r: bucket("agent:" + r["instance_id"], 2 ** 32))
        for r in pool[:N_AGENT]:
            r["agent"] = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261022)
    a = ap.parse_args()
    s = a.seed

    pool, dropped = a1_ebti.pool()
    a1, a1_info = a1_ebti.sample(pool, s)
    post = [r for r in a1 if r["variant"] == "post_cutoff"]
    th = threads.build(s, N_THREADS, post)
    a2_cn_records, a2_cn_info = a2_cn.build(s)

    blocks = {
        "A1": a1,
        "A2-policy": a8_policy.generate(s, 200, "policy_change"),
        "A2-cn": a2_cn_records,
        "A3": a3_match.generate(s, 300, "domestic") + th["A3-foreign"],
        "A4": th["A4-capture"] + a4_order.generate(s, 300, "invoice"),
        "A5": th["A5-promise"] + a5_promise.generate(s, 200, "allocate"),
        "A6": th["A6-order_up_to"] + a6_replenish.generate(s, 200, "po_release") + th["A6-net_requirements"],
        "A7": th["A7-supplier"] + a7_select.generate(s, 150, "prequalify") + a7_select.generate(s, 150, "carrier"),
        "A8": a8_policy.generate(s, 200, "returns") + a8_policy.generate(s, 150, "disposition")
              + a8_policy.generate(s, 150, "acceptance"),
    }
    manifest = {"seed": s, "files": {}, "a1_pool": {"eligible": len(pool), "dropped": dict(dropped), **a1_info},
                "a2_cn_pool": a2_cn_info}
    for name, recs in blocks.items():
        ids = [r["instance_id"] for r in recs]
        assert len(ids) == len(set(ids)), f"duplicate instance ids in {name}"
        flag(recs)
        path = OUT / f"{name}.jsonl"
        write_jsonl(path, recs)
        manifest["files"][name] = {
            "file": path.relative_to(REPO).as_posix(), "instances": len(recs),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "variants": dict(Counter(r["variant"] for r in recs)),
            "pilot": sum(r["pilot"] for r in recs), "repeat": sum(r["repeat"] for r in recs),
            "agent": sum(r["agent"] for r in recs),
            "in_threads": sum(1 for r in recs if r.get("thread_id"))}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    total = sum(f["instances"] for f in manifest["files"].values())
    for name, f in manifest["files"].items():
        print(f"{name:10s} {f['instances']:5d}  pilot {f['pilot']:4d}  repeat {f['repeat']:4d}  "
              f"threads {f['in_threads']:4d}  {f['variants']}")
    print(f"total {total} instances -> {OUT}")


if __name__ == "__main__":
    main()
