"""Teacher-written turn replies for the converted BFCL episodes (replaces bfcl_convert.py's "Done." templates, which taught the
model to answer a tool result with a bare "Done." instead of making the next call).

For each turn: the user's request, the calls made and their results -> a short reply stating the outcome with the concrete values;
turns without calls -> a reply that says which ability is missing (miss_func) or asks for the specific missing value (miss_param).
Output rows {"key": "<entry id>#<turn>", "text": ...} for `bfcl_convert.py --texts`.

  python code/synth/bfcl_texts.py --episodes data/episodes/bfcl_orig.jsonl --out data/synth/bfcl_texts.jsonl
"""
import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm import Pool  # noqa: E402

DONE = """An assistant operating the user's applications through functions has just handled this request.

Earlier conversation (most recent last):
{history}

Request: {user}

Function calls made, with their results:
{calls}

Write the assistant's reply to the user now that these calls are done: one or two short sentences that state what was done and
the key results (names, numbers, statuses) taken from the function results. Do not mention function names or JSON. Do not offer
further help. Output only the reply text."""

NONE = """An assistant operating the user's applications through functions received this request:

Earlier conversation (most recent last):
{history}

Request: {user}

Available functions: {tools}

{why}
Output only the reply text (one or two short sentences)."""

WHY = {"miss_func": "None of the available functions can perform what the request needs. Write the assistant's reply: say briefly "
                    "that it cannot do this with the functions currently available, naming the specific action it cannot perform.",
       "miss_param": "The request is missing a value the assistant needs and cannot find with the functions. Write the assistant's "
                     "reply: ask the user for that specific missing information."}


def turns(ep):
    """Yield (turn index, prior messages, user text, [(call, result)]) for each turn ending in an assistant text."""
    t, users, calls, start = 0, [], [], 0
    msgs = ep["messages"]
    for i, m in enumerate(msgs):
        if m["role"] == "user":
            if not users:
                start = i
            users.append(m["content"])
        elif m["role"] == "assistant" and m.get("tool_calls"):
            calls.append([m["tool_calls"][0]["function"], None])
        elif m["role"] == "tool":
            calls[-1][1] = m["content"]
        elif m["role"] == "assistant":
            yield t, msgs[:start], "\n".join(users), calls
            t, users, calls = t + 1, [], []


def brief(prior, n=6):
    # user messages only: the prior assistant replies are still the templates being replaced
    out = ["User: " + m["content"][:400] for m in prior if m["role"] == "user"][-n:]
    return "\n".join(out) or "(none)"


async def main_async(a):
    eps = [json.loads(l) for l in open(a.episodes)]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["key"] for l in open(a.out)}
    pool = Pool(concurrency=a.concurrency)
    out = open(a.out, "a")
    stats = {"ok": 0, "fail": 0}

    async def one(ep, t, prior, user, calls):
        key = f"{ep['id'][len('bfcl-'):]}#{t}"
        if key in done:
            return
        if calls:
            cs = "\n".join(f"- {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)}) -> {(r or '')[:600]}" for c, r in calls)
            prompt = DONE.format(history=brief(prior), user=user[:1500], calls=cs)
        else:
            cat = "miss_func" if ep["source"] == "bfcl_miss_func" else "miss_param"
            tools = ", ".join(x["function"]["name"] for x in ep["tools"])
            prompt = NONE.format(history=brief(prior), user=user[:1500], tools=tools, why=WHY[cat])
        text = await pool.text([{"role": "user", "content": prompt}], temperature=0.7, max_tokens=300)
        text = (text or "").strip().strip('"')
        if not text or len(text) > 600 or "{" in text:
            stats["fail"] += 1
            return
        out.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
        out.flush()
        stats["ok"] += 1
        if (stats["ok"] + stats["fail"]) % 200 == 0:
            print(stats, flush=True)

    jobs = [one(ep, *x) for ep in eps for x in turns(ep)]
    print("turns", len(jobs), "already done", len(done), flush=True)
    await asyncio.gather(*jobs)
    print("final:", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
