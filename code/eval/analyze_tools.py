"""Part 1 error taxonomy: joins the data, the raw predictions and the scorer's per-step rows.

For every step: family (bfcl / syn / retail), step type (user_call / user_text / must_call / tool_text) and, when wrong, a
failure class:
  decision_text     a call was required (must-call) and the reply was text
  decision_call     a text reply was required and the reply called a tool
  invalid / capped  unreadable <tool_call> block / hit the 1,024-token cap
  wrong_function    the first call names no acceptable function
  arg_keys          right function, argument key set differs (after defaults): missing / extra keys listed
  arg_values        right function and keys, some value differs (key, predicted vs gold listed)
Each class is reported with its count and the headline points it costs (weighted share of the total weight).

  python code/eval/analyze_tools.py --pred preds/X/tools.jsonl --steps preds/X/tools_steps.jsonl --out preds/X/tools_analysis
"""
import argparse
import collections
import json
import os
import sys

PACK = os.path.abspath(os.environ.get("BENCH_PACK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "bench")))
sys.path.insert(0, PACK)
from eval import format as F            # noqa: E402
from eval import score_tools as S       # noqa: E402

BFCL_HINT = {"ls", "cd", "cat", "lockDoors", "startEngine", "trading_login", "message_login", "authenticate_travel", "ticket_login",
             "authenticate_twitter", "post_tweet", "absolute_value", "get_stock_info", "create_ticket", "book_flight", "send_message"}


def family(rec):
    if rec["messages"] and rec["messages"][0]["role"] == "system":
        return "syn"
    names = {t["function"]["name"] for t in rec["tools"]}
    return "bfcl" if names & BFCL_HINT else "retail"


def step_type(rec):
    prev = rec["messages"][-1]["role"]
    if rec["acceptable_next"]:
        return "must_call" if not rec["first_step_eligible"] else "user_call"
    return "tool_text" if prev == "tool" else "user_text"


def classify(rec, reply):
    acc = rec["acceptable_next"]
    if reply is None:
        return "missing", {}
    if reply["capped"]:
        return "capped", {}
    if reply["invalid"]:
        return "invalid", {"why": reply.get("why")}
    calls = reply["calls"]
    if not acc:
        return ("decision_call", {"called": calls[0]["name"]}) if calls else ("ok", {})
    if not calls:
        return "decision_text", {"text": reply["text"][:200]}
    d = rec.get("defaults") or {}
    first = S._canon(calls[0], d)
    if any(S._same_call(first, S._canon(w, d)) for w in acc):
        return "ok", {}
    same_name = [S._canon(w, d) for w in acc if w["name"] == first["name"]]
    if not same_name:
        return "wrong_function", {"pred": first["name"], "gold": [w["name"] for w in acc]}
    g = same_name[0]
    pk, gk = set(first["arguments"]), set(g["arguments"])
    if pk != gk:
        return "arg_keys", {"fn": g["name"], "missing": sorted(gk - pk), "extra": sorted(pk - gk)}
    diff = {k: [first["arguments"][k], g["arguments"][k]] for k in gk if not S._same_value(first["arguments"][k], g["arguments"][k])}
    return "arg_values", {"fn": g["name"], "diff": diff}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(PACK, "data", "public_test.jsonl.gz"))
    ap.add_argument("--pred", required=True)
    ap.add_argument("--steps", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = {r["id"]: r for r in F.iter_jsonl(a.data)}
    preds, _ = F.load_predictions(a.pred)
    rows = {r["id"]: r for r in F.iter_jsonl(a.steps)}
    W = F.settings()["must_call_weight"]
    total_w = sum(W if (r["acceptable_next"] and not r["first_step_eligible"]) else 1 for r in data.values())
    cells = collections.defaultdict(lambda: [0, 0, 0.0])         # (fam, type) -> [n, n_right, weight_lost]
    fails = collections.defaultdict(lambda: [0, 0.0])             # (fam, type, class) -> [n, weight_lost]
    samples = collections.defaultdict(list)
    os.makedirs(a.out, exist_ok=True)
    for sid, rec in data.items():
        fam, st = family(rec), step_type(rec)
        w = W if st == "must_call" else 1
        row = rows.get(sid)
        right = bool(row and row["step"])
        c = cells[(fam, st)]
        c[0] += 1
        c[1] += right
        if right:
            continue
        c[2] += w
        reply = F.read_reply(preds.get(sid), "lenient")
        cls, info = classify(rec, reply)
        if cls == "ok":   # wrong only through the first-step rule bookkeeping (e.g. blank text at an eligible step)
            cls = "blank_or_other"
        fails[(fam, st, cls)][0] += 1
        fails[(fam, st, cls)][1] += w
        if len(samples[(fam, st, cls)]) < 40:
            samples[(fam, st, cls)].append({"id": sid, "info": info, "gold": rec["acceptable_next"],
                                             "output": (preds.get(sid) or {}).get("output", "")[:600],
                                             "last_msg": (rec["messages"][-1].get("content") or "")[:400]})
    lost = sum(c[2] for c in cells.values())
    print(f"headline (from rows) = {100 * (1 - lost / total_w):.2f}  | total weight {total_w}")
    print(f"\n{'family':7s} {'type':10s} {'n':>6s} {'acc':>7s} {'pts lost':>9s}")
    for (fam, st), (n, r, wl) in sorted(cells.items()):
        print(f"{fam:7s} {st:10s} {n:6d} {100 * r / n:6.1f}% {100 * wl / total_w:8.2f}")
    print(f"\n{'family':7s} {'type':10s} {'failure':16s} {'n':>6s} {'pts lost':>9s}")
    for (fam, st, cls), (n, wl) in sorted(fails.items(), key=lambda kv: -kv[1][1]):
        print(f"{fam:7s} {st:10s} {cls:16s} {n:6d} {100 * wl / total_w:8.2f}")
    with open(os.path.join(a.out, "samples.json"), "w") as f:
        json.dump({"|".join(k): v for k, v in samples.items()}, f, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"cells": {"|".join(k): v for k, v in cells.items()}, "fails": {"|".join(k): v for k, v in fails.items()},
                   "total_weight": total_w}, f, indent=1)


if __name__ == "__main__":
    main()
