"""Counterfactual buyer turns: the same negotiation history with only the private target price or budget changed so that the accept rule
(neg_policy.should_order) flips at one buyer turn, which becomes the episode's only trained turn. On the public set v4 orders at 24% of
turns whose price is >10% above the rule's threshold and waits at 7-29% of turns the rule accepts: it keys on how long the talk has run more
than on price against target. Pairs that differ only in that number teach the comparison itself.
  * accept -> wait: the target is lowered below the price (only when the offer-count branch does not fire), or the budget below the
    price * qty; the turn becomes a counter below the offer (clear of the new target) and a `wait`;
  * wait -> accept: the target is raised above the price (budget raised along if needed); the turn becomes an acceptance and an `order` of
    the standing offer.
Earlier buyer turns must keep the rule's answer under the new profile, or the episode is skipped.

  python code/synth/cf_negotiation.py --inp a.jsonl b.jsonl --out neg_cf_bal.jsonl --per-episode 3 --balance 1.2     (as in v5.sh)
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neg_policy import prices_in, rule_for, should_order  # noqa: E402
from scrub_claims import ACCEPT  # noqa: E402

COUNTER = ["Could you do ${p} for it?", "Thanks for the offer. Would you take ${p}?", "That is still more than I would like to pay. Could you come down to ${p}?",
           "I appreciate it, but I was hoping for something closer to ${p}.", "Would ${p} work for you?", "I can do ${p} if that works for you.",
           "Thanks. Is there any chance you could meet me at ${p}?", "That's a bit high for me. How about ${p}?"]


def set_profile(system, prof):
    for k in ("budget", "target_price"):
        system = re.sub(rf'("{k}":\s*)\d+(?:\.\d+)?', lambda m, v=prof[k]: m.group(1) + f"{v:.2f}", system, count=1)
    return system


def legal(prof, vo):
    return bool(vo) and vo["agree_price"] * vo.get("qty", 1) <= prof["budget"] + 1e-9


def decisions(ep, prof):
    """Per buyer turn (assistant message index, standing offer or None, rule answer) under prof."""
    out, k, t = [], 0, -1
    for i, m in enumerate(ep["messages"]):
        if m["role"] != "assistant":
            continue
        t += 1
        vo = ep["metas"][t]["valid_order"] if t < len(ep["metas"]) else None
        ok = legal(prof, vo)
        k += ok
        out.append((i, vo if ok else None, ok and should_order(prof, vo, k), vo))
    return out


def variant(ep, rng):
    prof = ep["profile"]
    dec = decisions(ep, prof)
    cands = [j for j, (_, _, _, vo) in enumerate(dec) if vo]
    rng.shuffle(cands)
    for j in cands:
        i, vo_ok, yes, vo = dec[j]
        p, q = vo["agree_price"], vo.get("qty", 1)
        ratio, kk = rule_for(prof["pain_point"])
        new = dict(prof)
        if yes:
            if rng.random() < 0.35 or (kk is not None and sum(1 for d in dec[:j + 1] if d[1]) >= kk):
                new["budget"] = round(p * q * rng.uniform(0.85, 0.97), 2)
                new["target_price"] = round(min(prof["target_price"], new["budget"] / q * rng.uniform(0.82, 0.92)), 2)
            else:
                new["target_price"] = round(p / (ratio * rng.uniform(1.06, 1.3)), 2)
        elif vo_ok or p * q > prof["budget"]:
            new["target_price"] = round(p / ratio * rng.uniform(1.0, 1.12), 2)
            new["budget"] = round(max(prof["budget"], p * q * rng.uniform(1.05, 1.3), new["target_price"] * rng.uniform(1.1, 1.3)), 2)
        else:
            continue
        nd = decisions(ep, new)
        if nd[j][2] == yes or any(a[2] != b[2] for a, b in zip(dec[:j], nd[:j])) or any(b[2] for b in nd[:j]):
            continue
        old_prices = [x for m in ep["messages"][:i] for x in prices_in(m.get("content"))]
        if any(abs(x - new[k]) < 0.01 * new[k] for x in old_prices for k in ("target_price", "budget")):
            continue
        msgs = [dict(m) for m in ep["messages"][:i]]
        msgs[0]["content"] = set_profile(msgs[0]["content"], new)
        if yes:     # now wait: counter below the offer, clear of the new target
            c = min(new["target_price"] * rng.uniform(0.82, 0.93), p * 0.95)
            text = rng.choice(COUNTER).replace("{p}", f"{c:.2f}")
            msgs.append({"role": "assistant", "content": text, "tool_calls": [{"type": "function", "function": {"name": "wait", "arguments": {}}}]})
        else:       # now accept the standing offer
            args = {"product_id": vo["product_id"], "agree_price": p, "qty": q, "evidence_message_ids": [vo["offer_message_id"]]}
            msgs.append({"role": "assistant", "content": rng.choice(ACCEPT), "tool_calls": [{"type": "function", "function": {"name": "order", "arguments": args}}]})
        out = {k: v for k, v in ep.items() if k not in ("messages", "metas", "train_steps", "skipped_steps")}
        out.update(id=f"{ep['id']}-cf{j}", profile=new, messages=msgs, train_steps=[i], cf=("accept->wait" if yes else "wait->accept"))
        return out
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-episode", type=int, default=1)
    ap.add_argument("--balance", type=float, default=0, help="keep every wait->accept turn and at most this many accept->wait turns per "
                    "wait->accept one (duplicate ids dropped); 0 keeps everything")
    a = ap.parse_args()
    n = {"accept->wait": 0, "wait->accept": 0, "none": 0}
    lines, seen = {"accept->wait": [], "wait->accept": []}, set()
    for path in a.inp:
        for l in open(path):
            ep = json.loads(l)
            for r in range(a.per_episode):
                v = variant(ep, random.Random(f"{ep['id']}-{r}"))
                if v is None:
                    n["none"] += 1
                    continue
                n[v["cf"]] += 1
                if a.balance and v["id"] in seen:
                    continue
                seen.add(v["id"])
                lines[v["cf"]].append(json.dumps(v, ensure_ascii=False) + "\n")
    print(n)
    with open(a.out, "w") as f:
        if a.balance:
            aw = lines["accept->wait"]
            aw = random.Random(5).sample(aw, min(len(aw), int(len(lines["wait->accept"]) * a.balance)))
            f.writelines(lines["wait->accept"] + aw)
            print("kept", len(lines["wait->accept"]), "wait->accept and", len(aw), "accept->wait")
        else:
            for v in lines["accept->wait"] + lines["wait->accept"]:
                f.write(v)


if __name__ == "__main__":
    main()
