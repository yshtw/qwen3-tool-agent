"""Stage 1 for the test's policy domains, used as an interface: keep each domain's system prompt and
tool schemas, and build our own database and executable tool code for them. Only the system prompt and the schemas are read from
the public test file; its dialogues, tool results and gold calls are never read, so nothing of them reaches the teacher.
Several database variants per domain give different people, ids and edge cases to the scenarios.

  python code/synth/domains_iface.py extract --data bench/data/public_test.jsonl.gz --out data/synth/iface.jsonl
  TEACHER_MODEL=claude-haiku-5-5 python code/synth/domains_iface.py build --iface data/synth/iface.jsonl --out data/synth/domains_T.jsonl --variants 3
"""
import argparse
import asyncio
import copy
import gzip
import json
import os
import random
import re
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from domains import CODE, FIX, SYS, TESTS, load_tools_class, now_compact, run_call, write_code  # noqa: E402
from llm import Pool  # noqa: E402

DB = """An assistant works under this system prompt:
{system}

Tools:
{tools}

Write the initial database as ONE JSON object mapping each collection name (plural snake_case) to a list of records, so that every
tool can be implemented on it. 8-16 records per collection, with ids in the formats the tool descriptions and the prompt use, and
dates relative to the current time in the prompt. Every fact the prompt states (named staff, fixed prices, limits, branches,
sites...) must hold in the data. Beyond those, invent new people and items: {variation}. Include the edge cases the policy talks
about: records whose status blocks an action, values at or near each limit, two people with similar names, expired or past-dated
items, restricted items, staff with different roles, records owned by someone else. Output only the JSON object."""

VARIATION = ["realistic and varied names from many backgrounds",
             "different names and ids than an obvious first draft, with several records per person",
             "a busy, messy state: many records in mixed statuses, some near the limits"]


def extract(a):
    seen = {}
    for l in gzip.open(a.data, "rt"):
        d = json.loads(l)
        m = d["messages"][0]
        if m["role"] != "system" or not m["content"].startswith("You are"):
            continue
        k = m["content"]
        tools = seen.setdefault(k, {})
        for t in d["tools"]:
            tools[t["function"]["name"]] = t
    with open(a.out, "w") as f:
        for i, (system, tools) in enumerate(seen.items()):
            f.write(json.dumps({"iface_id": f"if{i:02d}", "system_prompt": system, "tools": list(tools.values())}, ensure_ascii=False) + "\n")
    print(len(seen), "interfaces")


def now_of(system):
    m = re.search(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})", system)
    return now_compact(m.group(0)) if m else "2026-10-08 12:00"


def org_of(system):
    m = re.match(r"You are (?:the |a )?(.*?)(?:\.|,)", system)
    return m.group(1) if m else "the organization"


async def make(pool, it, v, rng):
    system, tools = it["system_prompt"], it["tools"]
    tj = json.dumps(tools, ensure_ascii=False)
    db = await pool.json([{"role": "system", "content": SYS}, {"role": "user", "content": DB.format(
        system=system, tools=tj, variation=VARIATION[v % len(VARIATION)])}], temperature=0.8, max_tokens=16000)
    if not isinstance(db, dict) or not db:
        return None, "db"
    shape = json.dumps({k: (x[0] if isinstance(x, list) and x else x) for k, x in db.items()}, ensure_ascii=False)
    code = await write_code(pool, [{"role": "system", "content": SYS}, {"role": "user", "content": CODE.format(
        design="System prompt of the assistant:\n" + system, tools=tj, db_shape=shape)}], temperature=0.5)
    if not code:
        return None, "code"
    tests = await pool.json([{"role": "system", "content": SYS}, {"role": "user", "content": TESTS.format(
        tools=tj, db=json.dumps(db, ensure_ascii=False))}], temperature=0.6, max_tokens=4000)
    if not isinstance(tests, list):
        return None, "tests"
    now = now_of(system)
    for attempt in range(3):
        errors = []
        try:
            inst = load_tools_class(code)(copy.deepcopy(db), now)
            for t in tests:
                if isinstance(t, dict):
                    _, err = run_call(inst, t.get("name"), t.get("arguments"))
                    if err and err != "missing method":
                        errors.append(f"{t.get('name')}({json.dumps(t.get('arguments'))}) -> {err}")
            missing = [x["function"]["name"] for x in tools if not hasattr(inst, x["function"]["name"])]
            if missing:
                errors.append(f"missing methods: {missing}")
        except Exception:  # noqa: BLE001
            errors.append(traceback.format_exc(limit=2)[-800:])
        if not errors:
            break
        if attempt == 2:
            return None, "code_tests"
        fixed = await write_code(pool, [{"role": "system", "content": SYS}, {"role": "user", "content": FIX.format(
            errors="\n".join(errors[:10]), code=code)}], temperature=0.4)
        if fixed:
            code = fixed
    return {"domain_id": f"dom-{it['iface_id']}v{v}", "iface_id": it["iface_id"], "design": {"org_name": org_of(system)},
            "system_prompt": system, "tools": tools, "db": db, "now": now, "code": code}, None


async def build_async(a):
    its = [json.loads(l) for l in open(a.iface)]
    done = {json.loads(l)["domain_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    pool = Pool(concurrency=a.concurrency)
    out = open(a.out, "a")
    fails = {}

    async def one(it, v):
        if f"dom-{it['iface_id']}v{v}" in done:
            return
        try:
            d, why = await make(pool, it, v, random.Random(v))
        except Exception as e:  # noqa: BLE001
            d, why = None, f"exc {e!r}"[:80]
        if d:
            out.write(json.dumps(d, ensure_ascii=False) + "\n")
            out.flush()
        else:
            fails[why] = fails.get(why, 0) + 1
        print(it["iface_id"], v, "ok" if d else why, flush=True)

    await asyncio.gather(*[one(it, v) for it in its for v in range(a.variants)])
    print("failures:", fails)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--data", required=True)
    e.add_argument("--out", required=True)
    b = sub.add_parser("build")
    b.add_argument("--iface", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--variants", type=int, default=3)
    b.add_argument("--concurrency", type=int, default=16)
    a = ap.parse_args()
    extract(a) if a.cmd == "extract" else asyncio.run(build_async(a))


if __name__ == "__main__":
    main()
