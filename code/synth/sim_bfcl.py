"""New episodes on BFCL's executable APIs (the test's BFCL family uses these APIs with new queries and new states).

Per episode: (1) a new initial state for the involved API classes (teacher edits a BFCL config: new names / values, same schema;
validated by loading it), (2) a multi-turn user script (formal role-play or terse commands), (3) the teacher acts as the assistant
against the real API classes, one call per message, each turn closed by a one-sentence reply, (4) variants built from the same
episode: miss_func (a needed function is absent until BFCL's "I have updated some more functions..." turn, where the turn is
replayed) and miss_param (the user first omits a needed value; the assistant asks; the user answers; the turn is replayed).

  python code/synth/sim_bfcl.py --out data/episodes/bfcl_new.jsonl --n 3000
"""
import argparse
import asyncio
import copy
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "data"))
import bfcl_env as B  # noqa: E402
from llm import Pool, tool_calls_of  # noqa: E402

NOTES = """You operate the user's applications through the provided functions.
- Make exactly one function call per message and wait for its result before the next one.
- Do exactly what the user asked, in the order asked, using the exact names, values and units the user gave. Do not add optional arguments the user did not ask for.
- Call prerequisites when the task needs them (e.g. log in or authenticate first, change into a directory before working on its files) using credentials or values the user or the state provides.
- When everything the user asked in this message is done, reply with ONE short sentence that states the outcome.
- If a function you would need is not in the list, do not call anything: say you cannot do it with the available functions.
- If a value you need is missing and cannot be found with the functions, do not guess: ask the user for it."""

STATE = """Here is the initial state of some applications, as JSON (one entry per application class):
{cfg}

Write a NEW initial state with the same JSON structure and field names, but different realistic content: different people,
user names, ids, files and folders with plausible contents, tweets, tickets, stocks, bookings, car settings, etc. Keep it about
the same size and keep every value of the same type. Output only the JSON object."""

SCRIPT = """You write test conversations for an assistant that controls these applications with functions:
{tools}

Current state (JSON):
{cfg}

Write a conversation of {k} user messages, sent one after another (the assistant completes each before the next).
Style: {style}
Each message asks for 1-3 concrete actions that the functions can perform on THIS state, using real names, ids, files and values
from it; later messages may build on earlier results ("the file you just found", "that ticket"). Mix lookups, updates and
calculations; use several different functions. Output a JSON list of {k} strings."""

STYLES = ["formal role-play: the user introduces a professional role and states requests in long, polite, precise sentences, "
          "e.g. 'As the bookkeeper responsible for ..., I request that you ...'",
          "terse commands, 5-20 words each, like 'Log me in as trader1 with password pass123 and show my account info.'",
          "casual chat, friendly and short, sometimes two requests in one message",
          "mixed: some long detailed requests, some very short follow-ups"]

PARAM = """A user message to an assistant: "{msg}"
The assistant then made these calls: {calls}
Rewrite the message so that ONE value the calls need ({hint}) is missing and cannot be inferred (e.g. "move one of the files"
instead of naming it). Then write the short question the assistant should ask, and the user's answer that supplies the value.
Output JSON: {{"message": "...", "question": "...", "answer": "..."}}"""


def oa(msgs, notes):
    out, k = [{"role": "system", "content": notes}], 0
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            k += 1
            f = m["tool_calls"][0]["function"]
            out.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{k}", "type": "function", "function": {
                "name": f["name"], "arguments": json.dumps(f["arguments"])}}]})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": f"c{k}", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def call_msg(c):
    return {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]}


async def run_turn(pool, env, msgs, tools, max_calls=8):
    """Assistant acts on the last user message; returns the appended messages or None."""
    names = {t["function"]["name"] for t in tools}
    new = []
    for k in range(max_calls + 1):
        ch = await pool.chat(oa(msgs + new, NOTES), tools=tools, temperature=0.2, max_tokens=2000)
        if ch is None:
            return None
        calls = tool_calls_of(ch)
        if calls and k < max_calls:
            for c in calls:
                if c["name"] not in names or not isinstance(c["arguments"], dict):
                    return None
                out, _ = env.call(c["name"], c["arguments"])
                new += [call_msg(c), {"role": "tool", "name": c["name"], "content": out}]
            continue
        text = (ch.message.content or "").split("</think>")[-1].strip()
        if not text:
            return None
        new.append({"role": "assistant", "content": text})
        return new
    return None


def turns_of(msgs):
    """Split messages into turns: [(user_msg, [assistant/tool msgs])]."""
    out = []
    for m in msgs:
        if m["role"] == "user":
            out.append([m, []])
        else:
            out[-1][1].append(m)
    return out


def flatten(turns):
    return [x for u, rest in turns for x in [u] + rest]


def miss_func_variant(ep, rng, classes, excluded):
    turns = turns_of(ep["messages"])
    seen = set()
    cands = []
    for t, (u, rest) in enumerate(turns):
        fns = [m["tool_calls"][0]["function"]["name"] for m in rest if m.get("tool_calls")]
        new = [f for f in fns if f not in seen]
        if t > 0 and new:
            cands.append((t, new[0]))
        seen |= set(fns)
    if not cands:
        return None
    t, f = rng.choice(cands)
    full = B.tools_for(classes, excluded)
    hidden = B.tools_for(classes, excluded | {f})
    cant = {"role": "assistant", "content": rng.choice([
        f"I can't do that with the functions available to me right now.",
        f"Sorry, none of my available functions can do that part of the request, so I can't complete it.",
        f"I'm unable to complete this request because the function it needs isn't available."])}
    pre = turns[:t]
    new_turns = pre + [[turns[t][0], [cant]], [{"role": "user", "content": B.ADD_FUNCTIONS_PROMPT}, turns[t][1]]] + turns[t + 1:]
    msgs = flatten(new_turns)
    start = len(flatten(pre + [[turns[t][0], [cant]]]))
    return {**ep, "id": ep["id"] + "-mf", "source": "bfcl_new_miss_func", "messages": msgs, "tools": hidden,
            "tool_segments": [[start, full]]}


async def miss_param_variant(pool, ep, rng):
    turns = turns_of(ep["messages"])
    cands = [t for t, (u, rest) in enumerate(turns) if any(m.get("tool_calls") and m["tool_calls"][0]["function"]["arguments"] for m in rest)]
    if not cands:
        return None
    t = rng.choice(cands)
    u, rest = turns[t]
    calls = [m["tool_calls"][0]["function"] for m in rest if m.get("tool_calls")]
    hint = next(f"{k}={json.dumps(v)}" for c in calls for k, v in c["arguments"].items())
    obj = await pool.json([{"role": "user", "content": PARAM.format(msg=u["content"], calls=json.dumps(calls), hint=hint)}], temperature=0.6, max_tokens=600)
    if not isinstance(obj, dict) or not all(isinstance(obj.get(k), str) and obj[k] for k in ("message", "question", "answer")):
        return None
    new_turns = turns[:t] + [[{"role": "user", "content": obj["message"]}, [{"role": "assistant", "content": obj["question"]}]],
                             [{"role": "user", "content": obj["answer"]}, rest]] + turns[t + 1:]
    return {**ep, "id": ep["id"] + "-mp", "source": "bfcl_new_miss_param", "messages": flatten(new_turns)}


async def episode(pool, seed_entry, i, rng):
    classes = list(seed_entry["involved_classes"])
    extra = [c for c in B.CLASS_MODULE if c not in classes]
    if rng.random() < 0.4 and extra:
        classes.append(rng.choice(extra))
    excluded = set(seed_entry.get("excluded_function") or [])
    base_cfg = {c: v for c, v in seed_entry["initial_config"].items() if c in classes}
    cfg = base_cfg
    if base_cfg and rng.random() < 0.85:
        obj = await pool.json([{"role": "user", "content": STATE.format(cfg=json.dumps(base_cfg)[:12000])}], temperature=0.9, max_tokens=6000)
        if isinstance(obj, dict) and set(obj) == set(base_cfg):
            try:
                B.Env(classes, obj)
                cfg = obj
            except Exception:  # noqa: BLE001
                cfg = base_cfg
    tools = B.tools_for(classes, excluded)
    tl = "\n".join(f"- {t['function']['name']}: {t['function']['description'][:160]}" for t in tools)
    k = rng.choice([2, 3, 3, 4, 4, 5])
    script = await pool.json([{"role": "user", "content": SCRIPT.format(tools=tl, cfg=json.dumps(cfg)[:10000], k=k, style=rng.choice(STYLES))}],
                             temperature=0.9, max_tokens=2500)
    if not isinstance(script, list) or not all(isinstance(s, str) for s in script):
        return None, "script"
    env = B.Env(classes, cfg, long_context=rng.random() < 0.15, seed=i)
    msgs = []
    for u in script[:6]:
        msgs.append({"role": "user", "content": u})
        new = await run_turn(pool, env, msgs, tools)
        if new is None:
            return None, "turn"
        msgs += new
    if sum(1 for m in msgs if m.get("tool_calls")) < 2:
        return None, "few_calls"
    ep = {"id": f"bfclnew-{i:06d}", "source": "bfcl_new", "family": "bfcl", "messages": msgs, "tools": tools, "classes": classes}
    out = [ep]
    mf = miss_func_variant(ep, rng, classes, excluded)
    if mf and rng.random() < 0.6:
        out.append(mf)
    if rng.random() < 0.35:
        mp = await miss_param_variant(pool, ep, rng)
        if mp:
            out.append(mp)
    return out, None


async def main_async(a):
    seeds = []
    for cat in ("base", "miss_func", "miss_param", "long_context"):
        seeds += B.bfcl_multi_turn(cat)[0]
    pool = Pool(concurrency=a.concurrency)
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"].split("-mf")[0].split("-mp")[0] for l in open(a.out)}
    out = open(a.out, "a")
    stats = {}
    live = asyncio.Semaphore(a.concurrency)   # bounded live conversations keep the prompt cache warm

    async def one(i):
        if f"bfclnew-{i:06d}" in done:
            return
        rng = random.Random(a.seed * 1000003 + i)
        try:
            async with live:
                eps, why = await episode(pool, rng.choice(seeds), i, rng)
        except Exception as e:  # noqa: BLE001
            eps, why = None, "exc " + type(e).__name__
        for ep in eps or []:
            out.write(json.dumps(ep, ensure_ascii=False) + "\n")
        out.flush()
        stats[why or "ok"] = stats.get(why or "ok", 0) + 1
        if sum(stats.values()) % 50 == 0:
            print(dict(stats), flush=True)

    await asyncio.gather(*[one(i) for i in range(a.n)])
    print("final:", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
