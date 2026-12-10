"""Collect every number the report uses from the official score files (preds/<tag>/...) into one JSON: per checkpoint the Part 1
headline, must-call accuracy and per-family accuracy (overall and on split B), the Part 2 metrics (judged where available), the
reference timing policies on the public negotiations, and one example negotiation of the final adapter.

  python code/report/collect_results.py --out code/report/results.json     (on the server, from ~/tool-agent)
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import sys

ROOT = os.path.expanduser("~/tool-agent")
sys.path[:0] = [os.path.join(ROOT, "bench"), os.path.join(ROOT, "code/eval"), os.path.join(ROOT, "code/synth")]
from analyze_tools import family, step_type  # noqa: E402
from eval import format as F  # noqa: E402
from eval import score_negotiation as SN  # noqa: E402
from neg_policy import should_order  # noqa: E402

# the final adapter's lineage: (tag, stage, cumulative optimizer steps); each stage starts from the previous stage's last listed checkpoint
LINEAGE = [("base", "base", 0)] + [(f"v2_{s}", "v2", s) for s in (656, 1311, 1966, 2622, 3278)] + \
    [(f"v3_{s}", "v3", 3278 + s) for s in (575, 1150, 1725, 2300)] + [(f"v4_{s}", "v4", 5578 + s) for s in (590, 1181, 1772, 2362)] + \
    [(f"v5_{s}", "v5", 7940 + s) for s in (441, 883, 1324)]
SIDE = [("v6_1218", "v6", 9264 + 1218), ("v7_1137", "v7", 9264 + 1137)]     # branches from v5@1324 that were not kept
FINAL = "v5_1324"


def split_of(key):
    return "A" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 2 == 0 else "B"


def tools_metrics(tag, data):
    rep = json.load(open(f"{ROOT}/preds/{tag}/tools_report.json"))["headline"]
    out = {"headline": 100 * rep["with_first_step_rule"]["all"]["weighted_step_acc"],
           "step_acc": 100 * rep["with_first_step_rule"]["all"]["step_acc"],
           "tool_name_acc": 100 * rep["with_first_step_rule"]["all"]["tool_name_acc"]}
    w, c, mc = collections.Counter(), collections.Counter(), collections.Counter()
    for l in open(f"{ROOT}/preds/{tag}/tools_steps.jsonl"):
        s = json.loads(l)
        r = data[s["id"]]
        k = 10 if step_type(r) == "must_call" else 1
        ok = bool(s["step"] or s["credited"])
        for g in ("all", "p1_split_" + split_of(r["episode"]), "fam_" + family(r)):
            w[g] += k
            c[g] += k * ok
        if k == 10:
            mc["n"] += 1
            mc["ok"] += ok
            mc["n_" + family(r)] += 1
            mc["ok_" + family(r)] += ok
    out.update({g: 100 * c[g] / w[g] for g in w if g != "all"})
    out["must_call"] = 100 * mc["ok"] / mc["n"]
    fin = [json.loads(l)["finish_reason"] for l in open(f"{ROOT}/preds/{tag}/tools.jsonl")]
    out["capped"] = 100 * sum(f == "length" for f in fin) / len(fin)        # replies cut at the 1,024-token cap (always wrong)
    out.update({"must_call_" + f: 100 * mc["ok_" + f] / mc["n_" + f] for f in ("bfcl", "syn", "retail")})
    return out


def neg_metrics(tag, recs):
    path = f"{ROOT}/preds/{tag}/neg_report_judged.json"
    judged = os.path.exists(path)
    m = json.load(open(path if judged else f"{ROOT}/preds/{tag}/neg_report.json"))["metrics"]
    out = {"order": 100 * m["order_accuracy"], "volume": 100 * m["fill_rate"], "price": m["relative_price"], "n_orders": m["n_model_orders"]}
    if judged:
        out.update(response=100 * m["text_accuracy"], response_gold_steps=100 * m["text_accuracy_gold_steps"])
    preds = {p["id"]: p for p in F.iter_jsonl(f"{ROOT}/preds/{tag}/neg.jsonl")}
    timing = collections.Counter()
    by = {s: [0, 0, []] for s in "AB"}          # negotiations, volume, prices
    for neg, rs in recs.items():
        g = next(i for i, r in enumerate(rs) if r["gold_call"] == "order")
        first = None
        for i, r in enumerate(rs):
            call = SN.effective_call(SN.reply_of(preds.get(r["id"]), "lenient"))
            if call and call["name"] == "order" and SN.order_ok_hw(r["step_meta"], call["arguments"] if isinstance(call["arguments"], dict) else {}, False):
                first = i
                break
        timing["never" if first is None else "early" if first < g else "on_time"] += 1
        b = by[split_of(neg)]
        b[0] += 1
        if first is not None:
            b[1] += 1
            b[2].append(float(rs[first]["step_meta"]["valid_order"]["agree_price"]) / rs[g]["gold_price"])
    out["timing"] = dict(timing)
    out["p2_split_B"] = {"volume": 100 * by["B"][1] / by["B"][0], "price": sum(by["B"][2]) / len(by["B"][2])}
    return out


def profile_of(rec):
    import re
    return json.loads(re.search(r"\"private_profile\":\s*(\{.*?\})", rec["messages"][0]["content"], re.S).group(1))


def policies(recs):
    """Reference timing policies replayed on the gold histories (teacher-forced, as the evaluator does)."""
    def run(fire):
        vol, rel = 0, []
        for rs in recs.values():
            prof, k = profile_of(rs[0]), 0
            g = next(i for i, r in enumerate(rs) if r["gold_call"] == "order")
            for i, r in enumerate(rs):
                vo = r["step_meta"].get("valid_order")
                legal = bool(vo) and vo["agree_price"] * vo.get("qty", 1) <= prof["budget"] + 1e-9
                k += legal
                if legal and fire(prof, vo, k, i == g):
                    vol += 1
                    rel.append(vo["agree_price"] / rs[g]["gold_price"])
                    break
        return {"volume": 100 * vol / len(recs), "price": sum(rel) / len(rel)}
    return {"gold timing": run(lambda p, vo, k, g: g),
            "first legal offer": run(lambda p, vo, k, g: True),
            "offer <= target": run(lambda p, vo, k, g: vo["agree_price"] <= p["target_price"] + 1e-9),
            "offer <= 1.10 x target": run(lambda p, vo, k, g: vo["agree_price"] <= 1.10 * p["target_price"] + 1e-9),
            "accept rule (neg_policy)": run(lambda p, vo, k, g: should_order(p, vo, k))}


def example(recs, tag):
    """A negotiation of three or more buyer turns in which the final adapter's every reply was judged acceptable and it ordered at the
    gold turn: per turn the seller's last message and the adapter's reply."""
    preds = {p["id"]: p for p in F.iter_jsonl(f"{ROOT}/preds/{tag}/neg.jsonl")}
    lab = {j["item"]: j["label"] for j in F.iter_jsonl(f"{ROOT}/preds/{tag}/judgments.jsonl")}
    for neg in sorted(recs):
        rs = recs[neg]
        if not 4 <= len(rs) <= 5:
            continue
        outs = [(preds[r["id"]]["output"] or "") for r in rs]
        if any("<tool_call>" in o and '"order"' in o for o in outs[:-1]) or '"order"' not in outs[-1]:
            continue
        if any(lab.get(r["id"], "Yes") != "Yes" for r in rs):
            continue
        prof = profile_of(rs[0])
        turns = []
        for r, o in zip(rs, outs):
            last = r["messages"][-1]
            turns.append({"seller": last["content"] if last["role"] == "user" else "", "buyer": o, "gold_call": r["gold_call"]})
        return {"negotiation": neg, "profile": prof, "gold_price": rs[-1]["gold_price"], "turns": turns}
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = {r["id"]: r for r in F.iter_jsonl(f"{ROOT}/bench/data/public_test.jsonl.gz")}
    recs = collections.defaultdict(list)
    for l in gzip.open(f"{ROOT}/bench/data/public_test_negotiation.jsonl.gz", "rt"):
        d = json.loads(l)
        recs[d["negotiation"]].append(d)
    for rs in recs.values():
        rs.sort(key=lambda r: r["msg_idx"])
    out = {"lineage": [], "side": [], "final": FINAL}
    for key, rows in (("lineage", LINEAGE), ("side", SIDE)):
        for tag, stage, step in rows:
            if not os.path.exists(f"{ROOT}/preds/{tag}/neg_report.json"):
                print("missing", tag)
                continue
            out[key].append({"tag": tag, "stage": stage, "step": step, **tools_metrics(tag, data), **neg_metrics(tag, recs)})
            print(tag, round(out[key][-1]["headline"], 1), flush=True)
    out["policies"] = policies(recs)
    out["example"] = example(recs, FINAL)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
