"""Teacher selection only (never training data): run a candidate teacher on a sample of public-test steps exactly as the student
would see them (messages + tools), and write predictions in the evaluator's pre-parsed format, so the official scorer measures how
closely that teacher reproduces the gold behaviour (Part 1 headline; Part 2 order timing / validity).

  TEACHER_URLS=... TEACHER_MODEL=... python code/eval/teacher_agreement.py --data bench/data/public_test_negotiation.jsonl.gz \
      --out preds/teacher_X/neg.jsonl --n-episodes 300
then: python bench/eval.py score --data ... --pred preds/teacher_X/neg.jsonl --only-predicted
"""
import argparse
import asyncio
import collections
import gzip
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "synth"))
from llm import Pool, tool_calls_of  # noqa: E402
from sim_domains import NOTES  # noqa: E402


def to_openai(msgs):
    out, k = [], 0
    for m in msgs:
        if m["role"] == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                k += 1
                a = tc["function"]["arguments"]
                tcs.append({"id": f"c{k}", "type": "function", "function": {"name": tc["function"]["name"],
                                                                         "arguments": a if isinstance(a, str) else json.dumps(a)}})
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": f"c{k}", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


async def main_async(a):
    rows = [json.loads(l) for l in gzip.open(a.data, "rt", encoding="utf-8") if l.strip()]
    key = "negotiation" if "negotiation" in rows[0] else "episode"
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    keys = sorted(groups)
    if a.split:     # a fixed half of the episodes: tune the teacher's notes on A, confirm on B
        keys = [k for k in keys if (int(hashlib.md5(k.encode()).hexdigest(), 16) % 2 == 0) == (a.split == "A")]
    random.Random(a.seed).shuffle(keys)
    if a.must_call_steps:   # a sample of must-call steps (a call that is not the first after a user message: the steps weighing x10)
        steps = [r for k in keys for r in groups[k] if r.get("acceptable_next") and not r.get("first_step_eligible")]
        pick = steps[:a.must_call_steps]
        keys = sorted({r[key] for r in pick})
    else:
        pick = [r for k in keys[:a.n_episodes] for r in groups[k]]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = {json.loads(l)["id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    pool = Pool(concurrency=a.concurrency)
    guides = json.load(open(a.guides)) if a.guides else {}
    f = open(a.out, "a")

    async def one(r):
        if r["id"] in done:
            return
        msgs = to_openai(r["messages"])
        if a.notes and msgs and msgs[0]["role"] == "system":     # the synthesis teacher's operating notes (sim_domains.NOTES)
            msgs[0] = dict(msgs[0], content=msgs[0]["content"] + "\n\n" + (open(a.notes_file).read().strip() if a.notes_file else NOTES))
            if guides:      # derive_guides.py: per-domain procedures from the other split's gold statistics
                msgs[0]["content"] += "\n" + guides.get(hashlib.md5(r["messages"][0]["content"].encode()).hexdigest(), "")
        ch = await pool.chat(msgs, tools=r["tools"], temperature=0.0, max_tokens=a.max_tokens, thinking=a.thinking)
        if ch is None:
            return
        calls = [c for c in tool_calls_of(ch) if isinstance(c["arguments"], dict)]
        text = (ch.message.content or "").split("</think>")[-1].strip()
        f.write(json.dumps({"id": r["id"], "tool_calls": calls, "text": text}, ensure_ascii=False) + "\n")
        f.flush()

    await asyncio.gather(*[one(r) for r in pick])
    print(f"wrote predictions for {len(pick)} steps from {min(a.n_episodes, len(keys))} groups -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-episodes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--notes", action="store_true", help="append the policy-domain teacher's operating notes to the system prompt")
    ap.add_argument("--notes-file", default="", help="use these operating notes instead of sim_domains.NOTES (with --notes)")
    ap.add_argument("--split", choices=["A", "B"], help="only one fixed half of the episodes")
    ap.add_argument("--guides", default="", help="per-domain procedure guides (derive_guides.py) appended after the notes")
    ap.add_argument("--must-call-steps", type=int, default=0, help="score this many must-call steps (sampled over the episodes) instead of whole episodes")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
