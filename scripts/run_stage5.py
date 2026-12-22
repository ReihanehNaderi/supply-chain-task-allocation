"""Run the Stage 5 measurements (ADR 0018): dry run, liveness, pilot, main grid.

Modes:
  dry-run   no key, no call: counts the calls each mode would make and estimates their cost from the
            rendered prompt sizes (about 4 characters per token), the output assumptions of ADR 0018
            (light 600, mid 1,000, strong 1,500 tokens per call; 800 per agent turn, 6 turns) and
            OpenRouter's public prices. With --measured, output tokens per call are taken from a
            pilot's scored file instead.
  liveness  one call per prompt task and arm, one Jev call per Jev task, one agent episode per arm.
  pilot     every instance flagged `pilot` (all arms; Jev where it applies; agent episodes of the
            pilot instances flagged `agent`), under the pilot ceiling and the total ceiling.
  main      every instance; repetitions 1 and 2 of the instances flagged `repeat`; all agent episodes.
            Calls already made (pilot included) come from the cache and are not billed again.

Every call is logged by the client; this script writes the scored rows (<run>-scored.jsonl), the
agent episodes (<run>-agents.jsonl) and the run metadata (<run>-meta.json) to results/experiment_logs/.

Usage (from the project root):
    python scripts/run_stage5.py --mode dry-run
    python scripts/run_stage5.py --mode liveness
    python scripts/run_stage5.py --mode pilot --workers 4
    python scripts/run_stage5.py --mode main --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from instances import registry, scoring  # noqa: E402
from instances.common import read_jsonl  # noqa: E402
from llm import jev_questions, prompts  # noqa: E402
from llm.config import Settings  # noqa: E402

INSTANCES = REPO / "data" / "instances"
LOGS = REPO / "results" / "experiment_logs"
OUT_TOKENS = {0: 600, 1: 1000, 2: 1500}  # by arm position: light, mid, strong (ADR 0018)
AGENT_TURNS, AGENT_TURN_IN, AGENT_TURN_OUT = 6, 4000, 800


def load_instances() -> list[dict]:
    out = []
    for path in sorted(INSTANCES.glob("*.jsonl")):
        out += read_jsonl(path)
    return out


def plan(mode: str, instances: list[dict]) -> list[tuple[dict, int]]:
    """(instance, repetition) pairs for the single-call arms."""
    if mode == "liveness":
        first = {}
        for r in instances:
            s = registry.spec(r["archetype"], r["variant"])
            first.setdefault((s.prompt, s.task, r["archetype"]), r)
        return [(r, 0) for r in first.values()]
    if mode == "pilot":
        return [(r, 0) for r in instances if r["pilot"]]
    jobs = [(r, 0) for r in instances]
    jobs += [(r, k) for r in instances if r["repeat"] for k in (1, 2)]
    return jobs


def agents_for(mode: str, instances: list[dict]) -> list[dict]:
    flagged = [r for r in instances if r["agent"]]
    if mode == "liveness":
        return flagged[:1]
    if mode == "pilot":
        return [r for r in flagged if r["pilot"]]
    return flagged


def render(r: dict) -> tuple[list[dict], str, registry.Spec]:
    s = registry.spec(r["archetype"], r["variant"])
    p = prompts.load(s.prompt)
    return p.messages(s.task, r["input"], s.schema), p.hash, s


def measurements(paths: list[str], instances: list[dict]) -> dict[str, dict]:
    """Per model, from earlier runs: the ratio of real input tokens to the chars/4 estimate, the mean
    output tokens per call, and the mean cost of an agent episode (from the matching -agents file)."""
    by_id = {r["instance_id"]: r for r in instances}
    acc = defaultdict(lambda: {"tokens_in": 0, "est_in": 0.0, "out": [], "episodes": []})
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            model = row["arm"].split("@")[0]
            if row["instance_id"] in by_id and row["prompt_tokens"]:
                acc[model]["tokens_in"] += row["prompt_tokens"]
                acc[model]["est_in"] += len(json.dumps(render(by_id[row["instance_id"]])[0], ensure_ascii=False)) / 4
                acc[model]["out"].append(row["completion_tokens"])
        agents = Path(p.replace("-scored.jsonl", "-agents.jsonl"))
        if agents.exists():
            for line in agents.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    ep = json.loads(line)
                    acc[ep["arm"].split("@")[0]]["episodes"].append(ep["cost_usd"])
    return {m: {"input_ratio": a["tokens_in"] / a["est_in"] if a["est_in"] else 1.0,
                "out": sum(a["out"]) / len(a["out"]) if a["out"] else None,
                "episode_cost": sum(a["episodes"]) / len(a["episodes"]) if a["episodes"] else None}
            for m, a in acc.items()}


def dry_run(args, settings: Settings, instances: list[dict]) -> None:
    from llm.client import fetch_prices
    models = [a.model for a in settings.arms] or ["openai/gpt-6-luna", "google/gemini-3.8-flash",
                                                  "anthropic/claude-sonnet-5.5"]
    prices = fetch_prices(models)
    measured = measurements(args.measured, instances) if args.measured else {}
    total = 0.0
    for mode in ("liveness", "pilot", "main"):
        jobs = plan(mode, instances)
        chars = sum(len(json.dumps(render(r)[0], ensure_ascii=False)) for r, _ in jobs)
        n_agents = len(agents_for(mode, instances))
        n_jev = sum(1 for r, _ in jobs if jev_questions.supported(r["archetype"], r["variant"]))
        print(f"\n{mode}: {len(jobs):,} calls per arm, {n_agents} agent episodes per arm, {n_jev:,} Jev calls; "
              f"input about {chars / 4 / 1e6:.2f} M tokens per arm (chars / 4)")
        cost_mode = 0.0
        for i, model in enumerate(models):
            p_in, p_out = prices[model]
            m = measured.get(model, {})
            out_tokens = m.get("out") or OUT_TOKENS.get(i, 1000)
            single = chars / 4 * m.get("input_ratio", 1.0) * p_in + len(jobs) * out_tokens * p_out
            per_episode = m.get("episode_cost") or AGENT_TURNS * (AGENT_TURN_IN * p_in + AGENT_TURN_OUT * p_out)
            agent = n_agents * per_episode
            cost_mode += single + agent
            source = "measured" if m.get("out") else "assumed"
            print(f"  {model:32s} single ${single:8.2f}  agents ${agent:7.2f}  ({source}: output {out_tokens:.0f} "
                  f"tokens per call, input x{m.get('input_ratio', 1.0):.2f}, ${per_episode:.4f} per episode)")
        print(f"  mode total ${cost_mode:.2f}")
        if mode == "main":
            total = cost_mode
    print(f"\nmain grid (pilot calls reused from the cache): about ${total:.2f}; with the OpenRouter fee (5.5 %): "
          f"${total * 1.055:.2f}; ceiling ${settings.budget_usd:.2f}")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    except OSError:
        return "unknown"


def run(args, settings: Settings, instances: list[dict]) -> None:
    from llm.agent import run_episode
    from llm.client import OpenRouterClient, fetch_prices
    from llm.ledger import CompositeLedger, Ledger
    from llm.typesafe import JevClient

    if not settings.arms or any("@" not in a.label for a in settings.arms):
        raise SystemExit("EXPERIMENT_MODELS must list pinned arms (model@provider) in .env")
    total = Ledger(ceiling_usd=settings.budget_usd, scope="stage5")
    ledgers = [total] + ([Ledger(ceiling_usd=settings.pilot_budget_usd, scope="pilot")]
                         if args.mode in ("liveness", "pilot") else [])
    ledger = CompositeLedger(*ledgers)
    run_id = f"{time.strftime('%Y%m%dT%H%M%S')}-{args.mode}"
    prices = fetch_prices([a.model for a in settings.arms])
    client = OpenRouterClient(settings, ledger, run_id=run_id, prices=prices)
    jev = JevClient(settings, ledger, run_id=run_id) if not args.no_jev else None
    jobs = plan(args.mode, instances)
    meta = {"run_id": run_id, "mode": args.mode, "git_commit": git_commit(), "arms": [a.label for a in settings.arms],
            "jev_model": settings.jev_model if jev else None, "prices_per_token": prices,
            "ceiling_usd": settings.budget_usd, "pilot_ceiling_usd": settings.pilot_budget_usd,
            "instances_manifest_sha256": hashlib.sha256((INSTANCES / "manifest.json").read_bytes()).hexdigest(),
            "prompt_hashes": sorted({render(r)[1] for r, _ in jobs}), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / f"{run_id}-meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    scored_path, agents_path = LOGS / f"{run_id}-scored.jsonl", LOGS / f"{run_id}-agents.jsonl"
    status = Counter()

    def one_llm(arm, r, rep):
        messages, phash, s = render(r)
        res = client.complete(arm, messages, instance_id=r["instance_id"], prompt_hash=phash, schema=s.schema,
                              repetition=rep, tags={"mode": "M2", "block": r["archetype"]})
        return scoring.score_call(asdict(res), r, s.scorer)

    def one_jev(r, rep):
        state, questions = jev_questions.build(r)
        res = jev.ask(state, questions, instance_id=r["instance_id"], prompt_hash="jev/v1", repetition=rep,
                      tags={"mode": "M2", "block": r["archetype"]})
        call = asdict(res)
        if res.ok:
            call["answer"] = jev_questions.to_answer(r, res.answer)
        return scoring.score_call(call, r, registry.spec(r["archetype"], r["variant"]).scorer)

    tasks = [(one_llm, (arm, r, rep)) for arm in settings.arms for r, rep in jobs]
    if jev:
        tasks += [(one_jev, (r, rep)) for r, rep in jobs if jev_questions.supported(r["archetype"], r["variant"])]
    with ThreadPoolExecutor(max_workers=args.workers) as pool, scored_path.open("a", encoding="utf-8") as out:
        futures = [pool.submit(fn, *a) for fn, a in tasks]
        for k, f in enumerate(as_completed(futures), 1):
            row = f.result()
            status[row["status"]] += 1
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if k % 200 == 0 or k == len(futures):
                print(f"{k}/{len(futures)} calls; spent ${total.spent():.2f}; {dict(status)}", flush=True)
    with agents_path.open("a", encoding="utf-8") as out:
        for arm in settings.arms:
            for r in agents_for(args.mode, instances):
                _, phash, _ = render(r)
                ep = run_episode(client, arm, r, phash)
                if ep["answer"] is not None:
                    s = registry.spec(r["archetype"], r["variant"])
                    ep["score"] = scoring.SCORERS[s.scorer](ep["answer"], r["truth"])
                out.write(json.dumps(ep, ensure_ascii=False) + "\n")
                status["agent_" + ep["status"]] += 1
    meta.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "status_counts": dict(status),
                 "spent_usd_total_ledger": total.spent()})
    (LOGS / f"{run_id}-meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done: {dict(status)}; Stage 5 spend so far ${total.spent():.2f} of ${settings.budget_usd:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["dry-run", "liveness", "pilot", "main"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-jev", action="store_true", help="skip the Jev arm")
    ap.add_argument("--measured", nargs="+", help="dry-run: scored files of earlier runs, for measured tokens")
    ap.add_argument("--arms", help="override the arms for this run (comma-separated model@provider), e.g. a "
                                   "one-off probe of a candidate model; the decided arms stay in .env")
    args = ap.parse_args()
    settings = Settings.load()
    if args.arms:
        from llm.config import Arm
        settings.arms = [Arm.parse(a) for a in args.arms.split(",")]
    instances = load_instances()
    if args.mode == "dry-run":
        dry_run(args, settings, instances)
    else:
        run(args, settings, instances)


if __name__ == "__main__":
    main()
