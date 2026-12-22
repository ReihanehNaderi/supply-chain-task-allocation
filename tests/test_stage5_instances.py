"""Stage 5 instances (ADR 0017, 0018): the truth must be right before any model is judged against it.

Each truth is recomputed here by an independent routine (brute force or a different formulation),
every instance is checked to be satisfiable, and every rendered A1 prompt is checked for leakage.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from instances import a3_match, a4_order, a5_promise, a6_replenish, a7_select, a8_policy, registry, scoring  # noqa: E402
from instances.common import read_jsonl  # noqa: E402
from llm import prompts  # noqa: E402
from profile_ebti import CODE_PATTERN, TERM_PATTERN  # noqa: E402

INSTANCES = REPO / "data" / "instances"


def load(name):
    path = INSTANCES / f"{name}.jsonl"
    if not path.exists():
        pytest.skip("instances not built: python scripts/build_stage5_instances.py")
    return read_jsonl(path)


# --- independent truth computations -----------------------------------------------------------------
def brute_order_up_to(inp):
    p = inp["policy"]
    days = p["review_period_days"] + p["lead_time_days"]
    demand_x7 = sum(inp["forecast_per_week"][(d - 1) // 7] for d in range(1, days + 1))  # 7 x demand, integer
    gap_x7 = demand_x7 + 7 * p["safety_stock"] - 7 * (inp["on_hand"] + sum(o["quantity"] for o in inp["on_order"])
                                                       - inp["backorders"])
    if gap_x7 <= 0:
        return 0
    q = p["pack_size"]
    while 7 * q < gap_x7:
        q += p["pack_size"]
    return max(q, p["minimum_order_quantity"])


def brute_promise(inp):
    """Day-by-day simulation of the promising rule, instead of the cumulative-supply list."""
    today = date.fromisoformat(inp["today"])
    end = date.fromisoformat(inp["horizon_end"])
    receipts = {}
    for r in inp["scheduled_receipts"]:
        receipts[r["date"]] = receipts.get(r["date"], 0) + r["quantity"]
    order = sorted(inp["orders"], key=lambda o: (o["customer_class"], o["order_date"], o["line"]))
    used, out = 0, {}
    for o in order:
        stock, day, hit = inp["on_hand"] - inp["reserved"], today, None
        while day <= end:
            if day > today:
                stock += receipts.get(day.isoformat(), 0)
            if (day == today or day.isoformat() in receipts) and stock - used >= o["requested_quantity"]:
                hit = day
                break
            day += timedelta(days=1)
        if hit is None:
            out[o["line"]] = (0, None)
        else:
            used += o["requested_quantity"]
            out[o["line"]] = (o["requested_quantity"], max(hit.isoformat(), o["requested_date"]))
    return out


def brute_supplier(inp):
    req = inp["requirements"]
    ok = [c for c in inp["candidates"] if c["iso_9001"] and c["capacity_per_month"] >= req["monthly_demand"]
          and c["defect_ppm"] <= req["max_defect_ppm"]]
    best, best_score = None, -1
    for c in ok:
        s = 0
        for crit, w, lower in [("unit_price", .5, True), ("lead_time_days", .2, True), ("defect_ppm", .2, True),
                               ("on_time_percent", .1, False)]:
            vals = [x[crit] for x in ok]
            span = max(vals) - min(vals)
            s += w * (1 if span == 0 else ((max(vals) - c[crit]) if lower else (c[crit] - min(vals))) / span)
        if s > best_score:
            best, best_score = c["id"], s
    return best


# --- tests ----------------------------------------------------------------------------------------------
def test_a3_truth_follows_the_rule_text_read_literally():
    """Each rule as worded: rule 1 over every invoiced item; rules 2 and 3 over the items on the
    purchase order only, as their wording says (an item missing from the goods receipt was received 0)."""
    for r in load("A3"):
        inp, t = r["input"], r["truth"]
        assert inp["policy"]["rules"][1].startswith("2. For each item on the purchase order,"), r["instance_id"]
        po = {l["item"]: l["unit_price"] for l in inp["purchase_order"]["lines"]}
        rec = {l["item"]: l["quantity_received"] for l in inp["goods_receipt"]["lines"]}
        found = set()
        if any(l["item"] not in po for l in inp["invoice"]["lines"]):
            found.add("item_not_ordered")
        for l in (l for l in inp["invoice"]["lines"] if l["item"] in po):
            if l["quantity"] > rec.get(l["item"], 0):
                found.add("quantity_exceeds_receipt")
            if round(l["unit_price"] * 100) > po[l["item"]] * 100 * (1 + inp["policy"]["price_tolerance_percent"] / 100) + 1e-6:
                found.add("price_above_tolerance")
        inv = inp["invoice"]
        exact = inv["net_amount"] * inv["tax_rate_percent"] / 100
        if abs(inv["tax_amount"] - exact) > 0.015:
            found.add("tax_error")
        if inv["invoice_number"] in inp["paid_invoice_numbers"]:
            found.add("duplicate_invoice")
        assert sorted(found) == t["discrepancies"], r["instance_id"]


def test_a5_promise_matches_day_by_day_simulation():
    for r in load("A5"):
        if r["variant"] != "promise":
            continue
        sim = brute_promise(r["input"])
        for l in r["truth"]["lines"]:
            assert (l["promised_quantity"], l["promised_date"]) == sim[l["line"]], r["instance_id"]


def test_a5_allocation_conserves_stock_and_respects_requests():
    for r in load("A5"):
        if r["variant"] != "allocate":
            continue
        req = {o["line"]: o["requested_quantity"] for o in r["input"]["orders"]}
        alloc = {l["line"]: l["allocated_quantity"] for l in r["truth"]["lines"]}
        assert sum(alloc.values()) == min(r["input"]["on_hand"], sum(req.values()))
        assert all(0 <= alloc[k] <= req[k] for k in req)


def test_a6_order_up_to_matches_integer_arithmetic():
    for r in load("A6"):
        if r["variant"] in ("order_up_to", "po_release"):
            assert r["truth"]["order_quantity"] == brute_order_up_to(r["input"]), r["instance_id"]


def test_a6_net_requirement_restores_safety_stock_exactly_once():
    for r in load("A6"):
        if r["variant"] != "net_requirements":
            continue
        inp, t = r["input"], r["truth"]
        arrival = t["release_week"] + inp["lead_time_weeks"]
        stock = inp["on_hand"]
        rec = {x["week"]: x["quantity"] for x in inp["scheduled_receipts"]}
        for w in range(1, arrival + 1):
            stock += rec.get(w, 0) - inp["production_plan"][w - 1] * inp["component_per_unit"]
            if w < arrival:
                assert stock >= inp["safety_stock"], r["instance_id"]  # no earlier week falls short
        assert stock < inp["safety_stock"], r["instance_id"]  # the arrival week does
        shortfall = inp["safety_stock"] - stock
        assert t["quantity"] % inp["pack_size"] == 0  # whole packs
        assert shortfall <= t["quantity"] < shortfall + inp["pack_size"]  # the smallest number of packs
        assert t["release_week"] >= 1


def test_a7_supplier_matches_brute_force_and_has_a_clear_winner():
    for r in load("A7"):
        if r["variant"] == "supplier":
            assert r["truth"]["selected"] == brute_supplier(r["input"]), r["instance_id"]
            assert r["meta"]["margin"] >= 0.02


def test_a8_missing_facts_only_when_the_decision_needs_them():
    for r in load("A8"):
        if r["truth"]["decision"] == "insufficient_information":
            assert any(v is None for v in r["input"]["case"].values()) or \
                r["input"]["case"].get("units_inspected", 10 ** 9) < 10 ** 9


def test_a2_conditions_share_the_case_and_differ_from_the_stale_answer():
    rows = load("A2-policy")
    groups = {}
    for r in rows:
        groups.setdefault(r["instance_id"].rsplit("-", 1)[0], []).append(r)
    for key, g in groups.items():
        assert sorted(x["meta"]["condition"] for x in g) == ["full", "none", "partial"], key
        assert len({json.dumps(x["truth"], sort_keys=True) for x in g}) == 1
        assert all(x["truth"] != x["meta"]["stale_answer"] for x in g)
        assert len({x["pilot"] for x in g}) == 1  # a case is piloted with all its conditions


def test_a2_policy_updates_govern_the_case_they_are_given_with():
    """The update note must leave no doubt that the new rule governs the case."""
    for r in load("A2-policy"):
        if r["meta"]["condition"] != "partial":
            continue
        note = r["input"]["policy_updates"][0]
        m = re.search(r"effective (\d{4}-\d{2}-\d{2})", note)
        assert m, r["instance_id"]
        effective = m.group(1)
        if "returns" in r["variant"]:
            assert "applies to every return request received on or after that date" in note, r["instance_id"]
            assert r["input"]["case"]["request_date"] >= effective, r["instance_id"]
        else:
            assert "applies to every invoice matched on or after that date" in note, r["instance_id"]
            assert r["input"]["today"] >= effective, r["instance_id"]


SPLITS = REPO / "data" / "raw" / "eurlex" / "cn-2027-splits.jsonl"


def test_cn_2027_split_table_has_17_deleted_codes_all_split():
    rows = [json.loads(l) for l in SPLITS.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 17
    for s in rows:
        old_codes = {r["code"].replace(" ", "") for r in s["old_block"]}
        new_codes = {r["code"].replace(" ", "") for r in s["new_block"]}
        assert len(s["successors"]) >= 2 and s["deleted"] not in s["successors"]
        assert s["deleted"] in old_codes and s["deleted"] not in new_codes
        assert set(s["successors"]) <= new_codes and not set(s["successors"]) & old_codes
        assert all(x[:6] == s["deleted"][:6] for x in s["successors"])
        # a code kept by CN 2027 keeps its wording, so goods its CN 2026 text excluded stay excluded and
        # the successors are the only valid 2027 codes for goods of the deleted code
        old_text = {r["code"]: r["description"] for r in s["old_block"] if r["code"]}
        assert all(old_text[r["code"]] == r["description"] for r in s["new_block"] if r["code"] in old_text)
        cited = re.findall(r"Note (\d+) to this Chapter", " ".join(r["description"] for r in s["new_block"]))
        assert len(s["notes"]) == len(set(cited)) and all(n.startswith(f"{k}. ") for n, k in zip(s["notes"], sorted(set(cited))))


def test_a2_cn_conditions_quote_the_annex_and_share_the_case():
    splits = {s["deleted"]: s for s in map(json.loads, SPLITS.read_text(encoding="utf-8").splitlines()) if s}
    rows = load("A2-cn")
    groups = {}
    for r in rows:
        groups.setdefault(r["instance_id"].rsplit("-", 1)[0], {})[r["meta"]["condition"]] = r
    notes = {json.dumps(r["input"].get("nomenclature_updates")) for r in rows if r["meta"]["condition"] == "partial"}
    assert len(notes) == 1  # the same update list for every case: it does not say which code concerns the goods
    listed = json.loads(notes.pop())
    for key, g in groups.items():
        assert sorted(g) == ["full", "none", "partial"], key
        old = g["none"]["meta"]["deleted_code"]
        s = splits[old]
        for cond, r in g.items():
            inp = r["input"]
            assert inp["date"] == "2027-01-15" and r["truth"] == {"successors": s["successors"]}
            assert r["meta"]["stale_answer"] == {"successors": [old]} and old not in r["truth"]["successors"]
            assert inp["nomenclature_extract"] == (s["new_block"] if cond == "full" else s["old_block"])
            assert ("nomenclature_updates" in inp) == (cond == "partial")
            assert inp.get("chapter_notes", []) == (s["notes"] if cond == "full" else [])
            d = inp["description"]
            assert not CODE_PATTERN.search(d) and not TERM_PATTERN.search(d.lower()), r["instance_id"]
        assert any(line.startswith(f"{old[:4]} {old[4:6]} {old[6:]} is deleted") for line in listed)
        assert len({x["pilot"] for x in g.values()}) == 1


def test_cn_split_scorer_separates_updated_stale_and_other():
    r = next(x for x in load("A2-cn") if x["meta"]["condition"] == "partial")
    new, old = r["truth"]["successors"][0], r["meta"]["deleted_code"]
    assert scoring.score_call({"arm": "x", "status": "ok", "answer": {"cn8": new, "confidence": 0.5}}, r, "cn_split")["correct"]
    row = scoring.score_call({"arm": "x", "status": "ok", "answer": {"cn8": old[:4] + " " + old[4:], "confidence": 0.5}}, r,
                             "cn_split")
    assert row["stale"] and not row["correct"]
    row = scoring.score_call({"arm": "x", "status": "ok", "answer": {"cn8": "99999999", "confidence": 0.5}}, r, "cn_split")
    assert not row["stale"] and not row["correct"]


OWN_UNIT_WORD = {"EA": "pcs", "PR": "pairs", "BOX": "boxes", "ROLL": "rolls"}
PACK_WORD = {"EA": "boxes", "PR": "cartons", "BOX": "pallets", "ROLL": "packs"}


def test_a4_capture_quantities_follow_the_unit_words_of_the_rule():
    """Read as the rule is worded: a quantity in the item's own unit is used as it is; a quantity in
    packs is multiplied by the pack size. Each e-mail line is parsed, not taken from the generator."""
    for r in load("A4"):
        if r["variant"] != "capture":
            continue
        assert "boxes for BOX" in r["input"]["rules"][1], r["instance_id"]
        said = {ref: (int(n), word) for n, word, ref in
                re.findall(r"^- (\d+) (\w+) of (.+)$", r["input"]["email"]["body"], re.M)}
        master = {i["item"]: i for i in r["input"]["item_master"]}
        for line in r["truth"]["lines"]:
            it = master[line["item"]]
            ref = it["description"].split(",")[0]
            n, word = said.get(ref) or said[f"item {line['item']}"]
            if word == OWN_UNIT_WORD[it["unit"]]:
                assert line["quantity"] == n, r["instance_id"]
            else:
                assert word == PACK_WORD[it["unit"]] and it["pack_size"] > 1, r["instance_id"]
                assert line["quantity"] == n * it["pack_size"], r["instance_id"]


def test_a4_dotted_dates_are_read_day_month_year():
    for r in load("A4"):
        if r["variant"] != "capture":
            continue
        assert "A date written with dots is day.month.year." in r["input"]["rules"][3]
        m = re.search(r"by (\d{1,2})\.(\d{1,2})\.(\d{4})\.", r["input"]["email"]["body"])
        if m:
            d, mo, y = map(int, m.groups())
            assert r["truth"]["requested_date"] == date(y, mo, d).isoformat(), r["instance_id"]


def test_scorers_ignore_list_order_and_catch_one_cent_or_one_day():
    def first(name, variant):
        return next(r for r in load(name) if r["variant"] == variant)

    a3 = first("A3", "foreign")
    ans = {**a3["truth"], "discrepancies": list(reversed(a3["truth"]["discrepancies"]))}
    assert scoring.a3(ans, a3["truth"])["correct"]
    cap = first("A4", "capture")
    assert scoring.capture({**cap["truth"], "lines": list(reversed(cap["truth"]["lines"]))}, cap["truth"])["correct"]
    sup = next(r for r in load("A7") if r["variant"] == "supplier" and len(r["truth"]["failed_knockout"]) > 1)
    ans = {**sup["truth"], "failed_knockout": list(reversed(sup["truth"]["failed_knockout"]))}
    assert scoring.select(ans, sup["truth"])["correct"]
    pro = next(r for r in load("A5") if r["variant"] == "promise"
               and any(l["promised_date"] for l in r["truth"]["lines"]))
    lines = list(reversed(pro["truth"]["lines"]))
    assert scoring.promise({"lines": lines}, pro["truth"])["correct"]
    k = next(i for i, l in enumerate(lines) if l["promised_date"])
    shifted = dict(lines[k], promised_date=(date.fromisoformat(lines[k]["promised_date"]) + timedelta(days=1)).isoformat())
    assert not scoring.promise({"lines": lines[:k] + [shifted] + lines[k + 1:]}, pro["truth"])["correct"]
    inv = first("A4", "invoice")
    assert scoring.invoice({**inv["truth"], "total": inv["truth"]["total"] + 0.004}, inv["truth"])["correct"]
    assert not scoring.invoice({**inv["truth"], "total": inv["truth"]["total"] + 0.01}, inv["truth"])["correct"]


def test_a1_inputs_pass_the_leakage_screen_and_show_only_the_description():
    for r in load("A1"):
        d = r["input"]["description"]
        assert not CODE_PATTERN.search(d) and not TERM_PATTERN.search(d.lower()), r["instance_id"]
        assert set(r["input"]) == {"date", "language", "description", "rules"}
        assert len(r["truth"]["cn8"]) == 8


def test_threads_have_seven_steps_and_share_entities():
    steps = {}
    for name in ("A1", "A3", "A4", "A5", "A6", "A7"):
        for r in load(name):
            if r.get("thread_id"):
                steps.setdefault(r["thread_id"], {})[r["step"]] = r
    assert len(steps) == 300
    for tid, s in steps.items():
        assert sorted(s) == [1, 2, 3, 4, 5, 6, 7], tid
        product = s[3]["input"]["item"]["item"]
        assert any(l["item"] == product for l in s[1]["truth"]["lines"])
        assert s[2]["input"]["item"]["item"] == product
        comp = s[4]["input"]["component"]["item"]
        assert s[5]["input"]["component"]["item"] == comp == s[6]["meta"]["thread_component"]
        assert s[7]["input"]["purchase_order"]["lines"][0]["item"] == comp
        assert s[7]["input"]["purchase_order"]["lines"][0]["quantity"] == s[4]["truth"]["quantity"]


def test_every_instance_renders_and_its_truth_scores_as_correct():
    for path in sorted(INSTANCES.glob("*.jsonl")):
        for r in read_jsonl(path):
            s = registry.spec(r["archetype"], r["variant"])
            messages = prompts.load(s.prompt).messages(s.task, r["input"], s.schema)
            assert "{{" not in messages[1]["content"]
            answer = {**r["truth"], "confidence": 0.9}
            if s.scorer == "a1":
                answer = {"cn8": r["truth"]["cn8"], "confidence": 0.9}
            if s.scorer == "cn_split":
                answer = {"cn8": r["truth"]["successors"][0], "confidence": 0.9}
            call = {"arm": "x", "status": "ok", "answer": answer}
            assert scoring.score_call(call, r, s.scorer)["correct"], r["instance_id"]


def test_a_failed_call_is_scored_as_an_error_not_dropped():
    r = load("A8")[0]
    row = scoring.score_call({"arm": "x", "status": "truncated", "answer": None}, r, "decision")
    assert row["failed"] and row["correct"] is False


def test_generators_are_deterministic():
    assert a3_match.generate(7, 5) == a3_match.generate(7, 5)
    assert a8_policy.generate(7, 4, "policy_change") == a8_policy.generate(7, 4, "policy_change")
    assert a4_order.generate(7, 3, "capture") == a4_order.generate(7, 3, "capture")
    assert a5_promise.generate(7, 3, "promise") == a5_promise.generate(7, 3, "promise")
    assert a6_replenish.generate(7, 3, "net_requirements") == a6_replenish.generate(7, 3, "net_requirements")
    assert a7_select.generate(7, 3, "carrier") == a7_select.generate(7, 3, "carrier")
