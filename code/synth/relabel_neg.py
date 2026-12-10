"""Re-time existing negotiation episodes to the accept rule of neg_policy.py.

For each episode, the buyer's first turn where should_order fires becomes the order turn:
  * it fires at the episode's own order turn: kept as is;
  * it fires earlier: the episode is cut there and that turn becomes a short acceptance (the teacher writes the text, the order call is
    built from the latest standing offer, so it always passes order_ok_hw);
  * it never fires: the episode is kept without its order turn (its earlier turns still teach when not to order).

  python code/synth/relabel_neg.py --inp data/episodes/neg_A.jsonl --out data/episodes/neg_A_rt.jsonl
"""
import argparse
import asyncio
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from llm import Pool  # noqa: E402
from neg_policy import should_order  # noqa: E402

FALLBACK = ["Thank you. I accept your offer of ${p:.2f} for one unit.", "That works for me. I'll take one unit at ${p:.2f}.",
            "Thank you for the offer. ${p:.2f} for one unit is acceptable, and I am placing the order now.",
            "Great, ${p:.2f} for one unit works. I'll place the order."]


def fire_turn(ep):
    turns = [i for i, m in enumerate(ep["messages"]) if m["role"] == "assistant"]
    k = 0
    for t, i in enumerate(turns):
        vo = ep["metas"][t]["valid_order"]
        k += vo is not None
        if should_order(ep["profile"], vo, k):
            return t, i, vo, turns
    return None, None, None, turns


def as_openai(msgs):
    return [{"role": m["role"], "content": m.get("content") or "",
             **({"tool_calls": [dict(tc, id=f"call_{i}_{j}", function=dict(tc["function"], arguments=json.dumps(tc["function"]["arguments"])))
                                for j, tc in enumerate(m["tool_calls"])]} if m.get("tool_calls") else {}),
             **({"tool_call_id": f"call_{i - 1}_0"} if m["role"] == "tool" else {})} for i, m in enumerate(msgs)]


async def accept_text(pool, prefix, vo, rng):
    note = (f"(simulator note) You accept the seller's latest offer ({vo['product_id']} at ${vo['agree_price']:.2f}, qty 1). Write only your "
            "reply to the seller: one or two short sentences saying you accept and are placing the order. Keep your persona's tone; do not "
            "mention your budget or target. No function call.")
    for _ in range(2):
        ch = await pool.chat(as_openai(prefix) + [{"role": "user", "content": note}], temperature=0.7, max_tokens=300)
        text = ((ch.message.content or "") if ch else "").split("</think>")[-1].strip()
        if text and "<tool_call>" not in text and len(text) < 500 and "budget" not in text.lower() and "target" not in text.lower():
            return text, "teacher"
    return rng.choice(FALLBACK).format(p=vo["agree_price"]), "fallback"


async def main_async(a):
    pool = Pool(concurrency=a.concurrency)
    eps = [json.loads(l) for l in open(a.inp)]
    stats = {}
    sem = asyncio.Semaphore(a.concurrency)

    async def one(ep):
        t, i, vo, turns = fire_turn(ep)
        rng = random.Random(ep["id"])
        if t == len(turns) - 1:
            stats["kept"] = stats.get("kept", 0) + 1
            return ep
        if t is None:
            ep = dict(ep, messages=ep["messages"][:turns[-1]], metas=ep["metas"][:len(turns) - 1], deal_price=None, no_order=True)
            stats["no_order"] = stats.get("no_order", 0) + 1
            return ep
        async with sem:
            text, how = await accept_text(pool, ep["messages"][:i], vo, rng)
        call = {"type": "function", "function": {"name": "order", "arguments": {
            "product_id": vo["product_id"], "agree_price": vo["agree_price"], "qty": vo["qty"], "evidence_message_ids": [vo["offer_message_id"]]}}}
        msgs = ep["messages"][:i] + [{"role": "assistant", "content": text, "tool_calls": [call]}]
        stats["cut_" + how] = stats.get("cut_" + how, 0) + 1
        return dict(ep, messages=msgs, metas=ep["metas"][:t + 1], deal_price=vo["agree_price"], retimed=True)

    out = await asyncio.gather(*[one(ep) for ep in eps])
    with open(a.out, "w") as f:
        for ep in out:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
    print("final:", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=64)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
