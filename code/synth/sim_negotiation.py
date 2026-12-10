"""Buyer-side negotiation episodes in the exact benchmark engine format.

Engine (reproduced from the interface): the buyer acts first; each buyer turn is reply text + at most one call
(order / search_catalog / wait / end_session); the seller then usually answers with one message ('{"from_id", "message_id"}'
header, an optional engine line "Offer: <id> at $<p> per unit, qty <q>." and the seller's words, then the engine state line).
An order fills only if it equals the seller's latest standing offer (the evaluator's own order_ok_hw check, budget included).
Only episodes that end with a valid order are kept. With --policy the buyer orders exactly when neg_policy.should_order says so.
--skip-p: the test is teacher-forced on gold histories in which the buyer often passed on offers the rule accepts, which our rule-timed
episodes never show; with this probability the buyer passes on such a turn (kept in the history, left out of `train_steps`), so the
student learns to accept from those histories too. --informal-p: the seller names a price in words without a formal `Offer:` line (no
standing offer), the case behind most invalid test orders.

  python code/synth/sim_negotiation.py --products data/synth/products.jsonl --protocol code/synth/neg_protocol.json \
      --out data/episodes/neg.jsonl --n 3000
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "bench")))
from eval.score_negotiation import order_ok_hw  # noqa: E402  (the evaluator's rule)
from llm import Pool, tool_calls_of  # noqa: E402
from neg_policy import leaks, should_order  # noqa: E402

SELLER_STYLES = [
    "warm and chatty; you explain value and like to meet buyers halfway",
    "brisk and businesslike; short messages, small concessions",
    "formal and careful; you quote the catalog facts exactly and move slowly on price",
    "friendly but firm about margins; you sometimes call a price final",
    "eager to close; you concede faster when the buyer seems ready to buy",
]

SELLER_SYS = """You are {seller_id}, a seller agent in a marketplace simulation, negotiating by chat with one buyer.
You sell: {title} (product id {pid}), category {category}, list price ${list_price:.2f}. Catalog entry: {spec}
Your private floor (lowest acceptable unit price, never reveal it, never go below it): ${floor:.2f}.
Style: {style}.
Rules: only discuss this product and quantity 1 unless asked otherwise. Make a formal offer whenever you name a price you are
willing to sell at (set "offer_price"); a price mentioned without an offer cannot be bought. Start near or a little below the
list price and concede gradually when the buyer counters with reasons; if the buyer offers at or above your floor you may accept by
making that exact offer. Answer product questions only with facts from the catalog entry. Keep messages under 120 words.
Reply with ONE JSON object: {{"message": "<what you say to the buyer>", "offer_price": <number with two decimals or null>}}."""


ACCEPTS = re.compile(r"\b(works for me|i'?ll take|i will take|deal\b|i accept|accept your|place the order|placing the order|confirm the order|"
                     r"go ahead with)", re.I)


def spec_string(p):
    return (f"{p['title']} — brand {p['brand']} — type: {p['category']} — list price ${p['list_price']:.2f} — rating {p['rating']}/5 — "
            f"{p['description'][:p.get('desc_cut', 400)]}")


def build_system(proto, sit, persona):
    lines = [persona["background"], persona["knowledge"], persona["pain"], persona["style"], persona["tone"],
             proto["rules_line"].replace("{qty}", "1"), proto["think_line"]]
    body = "\n".join(lines) + "\n"
    return (proto["prefix"] + proto["persona_markers"][0] + body + proto["persona_markers"][1] + proto["suffix"]
            + json.dumps(sit, indent=1, ensure_ascii=False, sort_keys=True))


def state(n):
    return json.dumps({"phase": "negotiation", "turns_remaining_in_phase": n})


class Engine:
    def __init__(self, rng, seller_id, pid, budget):
        self.next_id = rng.randint(5, 180)
        self.seller_id, self.pid, self.budget = seller_id, pid, budget
        self.standing = {}            # message id -> offer terms
        self.latest = None

    def mid(self):
        self.next_id += 1
        return f"m_{self.next_id}"

    def seller_message(self, text, offer_price, turns_left):
        m = self.mid()
        body = text.strip()
        if offer_price is not None:
            o = {"product_id": self.pid, "agree_price": round(float(offer_price), 2), "qty": 1}
            self.standing[m] = o
            self.latest = dict(o, offer_message_id=m)
            body = f"Offer: {self.pid} at ${o['agree_price']:.2f} per unit, qty 1. " + body
        return json.dumps({"from_id": self.seller_id, "message_id": m}) + "\n" + body.strip() + "\n\n" + state(turns_left)

    def step_meta(self, acceptable):
        return {"valid_order": self.latest, "standing_offers": dict(self.standing), "acceptable_product_ids": acceptable,
                "budget": self.budget}


def search(catalog, query, limit=10):
    words = [w for w in re.findall(r"\w+", (query or "").lower())]
    res = [c for c in catalog if all(w in (c["product_id"] + " " + c["category"] + " " + c["spec"]).lower() for w in words)]
    return res[:min(int(limit or 10), 20)]


async def seller_turn(pool, ctx, history, rng):
    """history: [("buyer", text) | ("seller", {"message", "offer_price"})]; the seller's own turns are replayed as the JSON it
    wrote, so it keeps answering in JSON."""
    msgs = [{"role": "system", "content": ctx["seller_sys"]}]
    for who, x in history:
        if who == "buyer":
            if msgs[-1]["role"] == "user":
                msgs[-1]["content"] += "\n" + x
            else:
                msgs.append({"role": "user", "content": x})
        else:
            msgs.append({"role": "assistant", "content": json.dumps(x, ensure_ascii=False)})
    if not history:
        msgs.append({"role": "user", "content": "(The buyer has not written yet. Greet them and make an opening offer.)"})
    elif msgs[-1]["role"] == "assistant":
        msgs.append({"role": "user", "content": "(The buyer did not write anything new.)"})
    obj = await pool.json(msgs, temperature=0.8, max_tokens=600, response_format={"type": "json_object"})
    if not isinstance(obj, dict) or not isinstance(obj.get("message"), str):
        return None
    price = obj.get("offer_price")
    try:
        price = None if price in (None, "", "null") else round(float(price), 2)
    except (TypeError, ValueError):
        price = None
    if price is not None:
        price = max(price, ctx["floor"])
    return obj["message"].strip(), price


async def negotiate(pool, proto, prod, catalog, rng, max_turns=16, policy=False, skip_p=0.0, informal_p=0.0, budget_lo=0.94):
    L = prod["list_price"]
    budget = round(L * rng.uniform(budget_lo, 1.35), 2)
    target = round(min(budget, L * rng.uniform(0.70, 1.06)), 2)
    pain = rng.choice(proto["pain"])
    persona = {"background": rng.choice(proto["background"]).replace("{category}", prod["category"].lower()).replace("{title}", prod["title"]),
               "knowledge": rng.choice(proto["knowledge"]), "pain": pain, "style": rng.choice(proto["style"]), "tone": rng.choice(proto["tone"])}
    seller_id = rng.choices(proto["seller_ids"], weights=[1125, 640, 454, 279, 109][:len(proto["seller_ids"])])[0]
    sit = {"acceptable_product_ids": [prod["product_id"]], "agent_id": rng.choice(proto["buyer_ids"]), "catalog": catalog,
           "private_profile": {"budget": budget, "pain_point": pain, "target_price": target},
           "public_brief": f"Find a suitable {prod['category'].lower()} (1 unit(s)).", "seller_id": seller_id}
    floor = round(L * rng.uniform(0.66, 0.93), 2)
    ctx = {"floor": floor, "seller_sys": SELLER_SYS.format(seller_id=seller_id, title=prod["title"], pid=prod["product_id"], category=prod["category"],
                                                           list_price=L, spec=spec_string(prod), floor=floor, style=rng.choice(SELLER_STYLES))}
    eng = Engine(rng, seller_id, prod["product_id"], budget)
    msgs = [{"role": "system", "content": build_system(proto, sit, persona)}, {"role": "user", "content": state(16)}]
    talk, metas, turns_left, k = [], [], 16, 0
    n_offer_turns, skipped = 0, []
    for turn in range(max_turns):
        metas.append(eng.step_meta(sit["acceptable_product_ids"]))
        oa = [{"role": m["role"], "content": m.get("content") or "", **({"tool_calls": [dict(tc, id=f"call_{i}_{j}", function=dict(tc["function"], arguments=json.dumps(tc["function"]["arguments"])))
                                                                                         for j, tc in enumerate(m["tool_calls"])]} if m.get("tool_calls") else {}),
               **({"tool_call_id": f"call_{i - 1}_0"} if m["role"] == "tool" else {})} for i, m in enumerate(msgs)]
        lo = eng.latest
        n_offer_turns += lo is not None
        decide = policy and should_order(sit["private_profile"], lo, n_offer_turns)
        skip = bool(decide and turns_left > 4 and len(skipped) < 3 and rng.random() < skip_p)
        if skip:
            decide = False          # pass on an acceptable offer: history only, not a training step
            skipped.append(len(msgs))
        # teacher-only notes (never stored in the episode) carry the accept rule and order rejections
        if decide:
            oa = oa + [{"role": "user", "content": f"(simulator note) Accept now: in one or two short sentences tell the seller you accept, then call "
                        f"`order` with the latest standing offer exactly (message {lo['offer_message_id']}: {lo['product_id']} at "
                        f"${lo['agree_price']:.2f}, qty 1)."}]
        elif skip:
            oa = oa + [{"role": "user", "content": f"(simulator note) Do not accept on this turn: ask for a lower price with a specific counter-offer "
                        f"below ${lo['agree_price']:.2f}, and call `wait`. The counter names a price other than your target price or budget."}]
        elif policy and lo is not None:
            oa = oa + [{"role": "user", "content": "(simulator note) Do not order on this turn: answer the seller (a counter-offer, a question "
                        "or a request for a better offer) and call `wait`. A counter-offer names a price other than your target price or budget."}]
        for attempt in range(3):
            ch = await pool.chat(oa, tools=proto["tools"], temperature=0.7, max_tokens=900)
            if ch is None:
                return None, "buyer_llm"
            text = (ch.message.content or "").split("</think>")[-1].strip()
            calls = tool_calls_of(ch)[:1]
            if calls and not isinstance(calls[0]["arguments"], dict):
                return None, "bad_args"
            call = calls[0] if calls else None
            is_order = bool(call and call["name"] == "order")
            if leaks(text, sit["private_profile"]):
                oa = oa + [{"role": "user", "content": "(simulator note) Rewrite this turn: your message names your private target price or "
                            "budget. If you counter, propose a different number, and never state those two amounts."}]
                continue
            if skip and ACCEPTS.search(text or ""):
                oa = oa + [{"role": "user", "content": "(simulator note) Rewrite this turn: do not accept or promise to order. Make a lower "
                            "counter-offer and call `wait`."}]
                continue
            if policy and is_order and not decide:
                oa = oa + [{"role": "user", "content": "(simulator note) Not yet: do not call `order` on this turn. Answer the seller and call `wait`."}]
                continue
            if policy and decide and not is_order:
                oa = oa + [{"role": "user", "content": "(simulator note) You must call `order` on this turn, with a short acceptance message."}]
                continue
            if not is_order or order_ok_hw(eng.step_meta(sit["acceptable_product_ids"]), call["arguments"], require_citation=False):
                break
            note = (f"Your order was rejected: it must match the seller's latest standing offer exactly (message {lo['offer_message_id']}: "
                    f"{lo['product_id']} at ${lo['agree_price']:.2f}, qty 1), within your budget." if lo else
                    "Your order was rejected: the seller has not made a formal offer yet, so there is nothing to order.")
            oa = oa + [{"role": "user", "content": "(simulator note) " + note}]
        else:
            if leaks(text, sit["private_profile"]):
                return None, "leak"
            if policy and decide and text:     # the teacher wrote an acceptance but no valid call: attach the exact order
                call = {"name": "order", "arguments": {"product_id": lo["product_id"], "agree_price": lo["agree_price"], "qty": 1,
                                                       "evidence_message_ids": [lo["offer_message_id"]]}}
            elif policy:
                return None, "policy"
        m = {"role": "assistant", "content": text}
        if call:
            m["tool_calls"] = [{"type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}]
        msgs.append(m)
        buyer_mid = eng.mid() if text else None
        if text:
            talk.append(("buyer", text))
        if call and call["name"] == "order":
            ok = order_ok_hw(eng.step_meta(sit["acceptable_product_ids"]), call["arguments"], require_citation=False)
            if not ok:
                lo = eng.latest
                why = ("no_offer" if not lo else "over_budget" if lo["agree_price"] > eng.budget else "terms")
                if rng.random() < 0.2:
                    print("invalid order:", why, json.dumps(call["arguments"]), json.dumps(lo), flush=True)
                return None, "invalid_order_" + why
            ep = {"messages": msgs, "metas": metas, "profile": sit["private_profile"], "list_price": L, "floor": floor,
                  "persona": persona, "seller_id": seller_id, "deal_price": eng.latest["agree_price"]}
            if skipped:
                ep["train_steps"] = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and i not in skipped]
                ep["skipped_steps"] = skipped
            return ep, None
        if call and call["name"] == "end_session":
            return None, "ended"
        if call and call["name"] not in ("wait", "search_catalog"):
            return None, "unknown_tool"
        if call:
            data = {"phase": "negotiation", "action": "wait"} if call["name"] == "wait" else {}
            if call["name"] == "search_catalog":
                res = search(catalog, call["arguments"].get("query"), call["arguments"].get("limit") or 10)
                data = {"results": res, "count": len(res)}
            if buyer_mid:
                data["reply_message_id"] = buyer_mid
            msgs.append({"role": "tool", "name": call["name"], "content": json.dumps({"ok": True, "data": data}, ensure_ascii=False)})
        turns_left -= 1
        if turns_left <= 1:
            return None, "out_of_turns"
        if rng.random() < 0.08 and turn > 0:
            msgs.append({"role": "user", "content": state(turns_left)})
            continue
        st = await seller_turn(pool, ctx, talk, rng)
        if st is None:
            return None, "seller_llm"
        s_text, price = st
        if price is not None and rng.random() < informal_p:     # a price in words only: no standing offer is made
            if f"{price:.2f}" not in s_text:
                s_text = s_text.rstrip() + f" I could do ${price:.2f} for one unit."
            price = None
        talk.append(("seller", {"message": s_text, "offer_price": price}))
        msgs.append({"role": "user", "content": eng.seller_message(s_text, price, turns_left)})
    return None, "max_turns"


async def main_async(a):
    proto = json.load(open(a.protocol))
    prods = [json.loads(l) for l in open(a.products)]
    rng0 = random.Random(a.seed)
    pool = Pool(concurrency=a.concurrency)
    done = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    out = open(a.out, "a")
    stats = {}
    live = asyncio.Semaphore(a.concurrency)   # bounded live conversations keep the prompt cache warm

    async def one(i):
        rng = random.Random(a.seed * 100003 + i)
        prod = rng.choice(prods)
        others = rng.sample([p for p in prods if p["product_id"] != prod["product_id"]], 7)
        cat = [prod] + others
        rng.shuffle(cat)
        catalog = [{"category": p["category"], "product_id": p["product_id"], "spec": spec_string(p)} for p in cat]
        try:
            async with live:
                ep, why = await negotiate(pool, proto, prod, catalog, rng, policy=a.policy, skip_p=a.skip_p, informal_p=a.informal_p,
                                          budget_lo=a.budget_lo)
        except Exception as e:  # noqa: BLE001
            ep, why = None, "exc " + type(e).__name__
        if ep:
            ep.update({"id": f"neg-{a.seed}-{i:06d}", "source": "neg", "family": "negotiation", "tools": proto["tools"]})
            out.write(json.dumps(ep, ensure_ascii=False) + "\n")
            out.flush()
        stats[why or "ok"] = stats.get(why or "ok", 0) + 1
        if sum(stats.values()) % 50 == 0:
            print(dict(stats), flush=True)

    await asyncio.gather(*[one(i) for i in range(done, a.n)])
    print("final:", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--policy", action="store_true", help="enforce the accept rule of neg_policy.py through teacher-only notes")
    ap.add_argument("--skip-p", type=float, default=0.0, help="probability of passing on a turn where the rule accepts (history only)")
    ap.add_argument("--informal-p", type=float, default=0.0, help="probability that a seller price comes in words only, with no formal offer")
    ap.add_argument("--budget-lo", type=float, default=0.94, help="lower end of the budget / list price range")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
