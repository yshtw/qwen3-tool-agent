"""Stage 1 of the policy-domain synthesis: new organizations (not the test's), each with a numbered policy, 8-12 tools, a database
and an executable Python implementation of the tools, auto-tested with teacher-written sample calls (repaired up to twice).

  TEACHER_URLS=http://localhost:8000/v1,... TEACHER_MODEL=Qwen/Qwen3.8-27B-FP8 \
  python code/synth/domains.py --seeds data/synth/domain_seeds.json --out data/synth/domains.jsonl --n 200
"""
import argparse
import asyncio
import copy
import json
import os
import random
import re
import signal
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm import Pool, extract_json  # noqa: E402

SYS = "You design realistic, self-consistent customer-service tool environments used to train AI assistants. Output exactly what is asked."

DESIGN = """Design a tool-using assistant environment for this kind of organization: {seed}

Return ONE JSON object with keys:
- "org_name": a specific fictional organization name (not a real company).
- "assistant_intro": 1-2 sentences, e.g. "You are the assistant for <org>. You help <who> with <what>, and you help verified <staff role> with <staff tasks>."
- "timezone": an IANA time zone; "now": a weekday plus date-time in {year} like "Thursday {year}-10-08 14:30"; "currency": a 3-letter code if money is involved, else null.
- "policy": a list of {n_rules} rules, each 1-4 sentences, concrete and checkable. Cover: identity verification before reading or changing anyone's records (which fields must match; on mismatch refuse and do not retry with guesses; similar names must be disambiguated by id), eligibility conditions with exact numbers (limits, time windows, statuses), fees or prices with exact amounts and discounts, lifecycle rules (which statuses the assistant may cancel or change, what needs a hand-off and to whom), staff-only actions that need a staff id with a specific role, {confirm_rule}refusing anything outside the rules politely with the proper hand-off, and reporting tool errors honestly without claiming success.
- "entities": 3-6 entity types, each {{"name": ..., "fields": [...]}}.
- "actions": the things users and staff can do (reads and writes)."""

CONFIRM = ["before any write action, summarise it and get an explicit yes from the user; ", "", ""]

TOOLS = """Environment design:
{design}

Write the tools as a JSON list of 8-12 functions in OpenAI format:
{{"type": "function", "function": {{"name": "snake_case_name", "description": "...", "parameters": {{"type": "object", "properties": {{...}}, "required": [...], "additionalProperties": false}}}}}}
Include: one or two verification/lookup tools for identity (e.g. verify_member with member_id and email), search/list/get tools for the main entities (filters as optional parameters), 2-4 write tools (create / cancel / assign / amend / transfer / decide ...), and the staff actions. Descriptions are 1-2 sentences and give id formats (e.g. "Booking ID, e.g. BK-7001"). Tools do not enforce the policy: they check that records exist and data is valid and return {{"error": "..."}} otherwise. Use only JSON-schema types string, integer, number, boolean, array, object; give enums where natural. Output only the JSON list."""

DB = """Environment design:
{design}

Tools:
{tools}

Write the initial database as ONE JSON object mapping each collection name (plural snake_case) to a list of records. 6-14 records per collection, consistent ids with prefixes (e.g. "BK-7001", "M-1003"), realistic names, emails, phone last-4s, statuses, dates relative to now ({now}), quantities and amounts. Include the edge cases the policy talks about: records whose status blocks an action, values at or near the limits, two people with similar names, expired or past-dated items, restricted items, staff with different roles, items in other states. Output only the JSON object."""

CODE = """Environment design:
{design}

Tools (OpenAI format):
{tools}

Database collections and one example record each:
{db_shape}

Write Python 3 code defining a class `Tools`:
- `__init__(self, db: dict, now: str)` stores `self.db = db` and `self.now = now` (format "YYYY-MM-DD HH:MM").
- one method per tool, named exactly like the tool, taking exactly the tool's parameters as keyword arguments (optional ones default to None).
- Methods read and mutate `self.db`, and return JSON-serializable dicts: lookups return the record or {{"results": [...]}} (with useful joined names), writes return the new/updated record with a "status" field; computed values (fees, remaining quantities, totals) are computed, not invented. New ids continue the existing numbering.
- Validation errors return {{"error": "<short reason>"}}; never raise.
- Only `import datetime, json, re, copy, math` are allowed; no randomness, no I/O, no prints.
Output only one ```python code block."""

TESTS = """Tools:
{tools}

Database:
{db}

Write 14 example tool calls that exercise every tool with realistic arguments taken from the database (also 3 that should return an error, e.g. unknown id). Output a JSON list of {{"name": ..., "arguments": {{...}}}}."""

FIX = """This Python code for the tools raised errors on these calls:
{errors}

Code:
```python
{code}
```
Return the corrected full code in one ```python block (same rules: class Tools, no imports beyond datetime, json, re, copy, math)."""


class Timeout(Exception):
    pass


def _alarm(sig, frm):
    raise Timeout()


def load_tools_class(code):
    ns = {"__name__": "domain_tools"}
    exec(compile(code, "<domain>", "exec"), ns)  # noqa: S102 - code written by our own local teacher for pure functions
    return ns["Tools"]


def run_call(inst, name, args, seconds=2):
    if not hasattr(inst, name):
        return {"error": f"unknown tool {name}"}, "missing method"
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        out = getattr(inst, name)(**(args or {}))
        json.dumps(out)
        if not isinstance(out, dict):
            return {"result": out}, None
        return out, None
    except Timeout:
        return None, "timeout"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"
    finally:
        signal.alarm(0)


def system_prompt(d, rng):
    head = rng.choice(["POLICY", "Policy:", "Policy", "RULES", "Policy rules:"])
    cur = f" All fees are in {d['currency']}." if d.get("currency") else ""
    rules = [r if re.match(r"^\d+[.)]", r.strip()) else f"{i + 1}. {r}" for i, r in enumerate(d["policy"])]
    return f"{d['assistant_intro']} Current time: {d['now']} {d['timezone']}.{cur}\n{head}\n" + "\n".join(rules)


def code_block(t):
    t = (t or "").split("</think>")[-1]
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", t, re.S)
    if m:
        return m.group(1)
    return t if re.search(r"^class Tools\b", t, re.M) else None


async def write_code(pool, messages, max_tokens=16000, **kw):
    """Code-writing call without thinking: with thinking the teacher spent the whole budget (32k tokens) reasoning and returned no
    code. Errors are caught by the generated tests and the FIX round instead."""
    for attempt in range(2):
        ch = await pool.chat(messages, thinking=False, max_tokens=max_tokens, **kw)
        if ch is None:
            return None
        code = code_block(ch.message.content)
        if code:
            return code
        print(f"no code (try {attempt}): finish={ch.finish_reason} content={len(ch.message.content or '')} chars "
              f"head={(ch.message.content or '')[:160]!r}", flush=True)
    return None


def now_compact(now):
    m = re.search(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2})", now)
    return f"{m.group(1)} {m.group(2)}" if m else "2026-10-08 12:00"


async def make_domain(pool, seed, idx, rng, tag=""):
    year = 2026
    design = await pool.json([{"role": "system", "content": SYS}, {"role": "user", "content": DESIGN.format(
        seed=seed, year=year, n_rules=rng.choice([7, 8, 9, 10]), confirm_rule=rng.choice(CONFIRM))}], thinking=True,
        temperature=0.8, top_p=0.95, max_tokens=12000)
    if not isinstance(design, dict) or not design.get("policy"):
        return None, "design"
    dj = json.dumps(design, ensure_ascii=False, indent=1)
    tools = await pool.json([{"role": "system", "content": SYS}, {"role": "user", "content": TOOLS.format(design=dj)}],
                            temperature=0.6, max_tokens=8000)
    if not isinstance(tools, list) or not (6 <= len(tools) <= 14):
        return None, "tools"
    tools = [t for t in tools if isinstance(t, dict) and t.get("function", {}).get("name")]
    tj = json.dumps(tools, ensure_ascii=False)
    db = await pool.json([{"role": "system", "content": SYS}, {"role": "user", "content": DB.format(design=dj, tools=tj, now=design.get("now"))}],
                         temperature=0.7, max_tokens=12000)
    if not isinstance(db, dict) or not db:
        return None, "db"
    shape = json.dumps({k: (v[0] if isinstance(v, list) and v else v) for k, v in db.items()}, ensure_ascii=False)
    code = await write_code(pool, [{"role": "system", "content": SYS}, {"role": "user", "content": CODE.format(
        design=dj, tools=tj, db_shape=shape)}], temperature=0.6, top_p=0.95)
    if not code:
        return None, "code"
    tests = await pool.json([{"role": "system", "content": SYS}, {"role": "user", "content": TESTS.format(
        tools=tj, db=json.dumps(db, ensure_ascii=False))}], temperature=0.6, max_tokens=4000)
    if not isinstance(tests, list):
        return None, "tests"
    now = now_compact(design.get("now", ""))
    for attempt in range(3):
        errors = []
        try:
            Tools = load_tools_class(code)
            inst = Tools(copy.deepcopy(db), now)
            for t in tests:
                if not isinstance(t, dict):
                    continue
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
            print(f"[{idx}] code_tests still failing:", " | ".join(errors[:3])[:600], flush=True)
            return None, "code_tests"
        fixed = await write_code(pool, [{"role": "system", "content": SYS}, {"role": "user", "content": FIX.format(
            errors="\n".join(errors[:10]), code=code)}], temperature=0.4)
        if fixed:
            code = fixed
    return {"domain_id": f"dom-{tag}{idx:04d}", "seed": seed, "design": design, "system_prompt": system_prompt(design, rng),
            "tools": tools, "db": db, "now": now, "code": code}, None


async def main_async(a):
    seeds = json.load(open(a.seeds))
    rng = random.Random(a.seed)
    rng.shuffle(seeds)
    if a.exclude:   # seeds already designed in an earlier run go last, so a new run covers new organizations first
        old = {json.loads(l)["seed"] for f in a.exclude.split(",") for l in open(f)}
        seeds = [s for s in seeds if s not in old] + [s for s in seeds if s in old]
    seeds = seeds[:a.n]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["seed"] for l in open(a.out)}
    pool = Pool(concurrency=a.concurrency)
    fails = {}
    out = open(a.out, "a")

    async def one(i, s):
        try:
            d, why = await make_domain(pool, s, i, random.Random(a.seed * 7919 + i), tag=a.tag)
        except Exception as e:  # noqa: BLE001
            d, why = None, f"exc {e!r}"[:80]
        if d:
            out.write(json.dumps(d, ensure_ascii=False) + "\n")
            out.flush()
        else:
            fails[why] = fails.get(why, 0) + 1
        print(f"[{i}] {s[:60]} -> {'ok' if d else why}", flush=True)

    await asyncio.gather(*[one(i, s) for i, s in enumerate(seeds) if s not in done])
    print("failures:", fails)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--exclude", default="", help="comma-separated domain files whose seeds are used only after the new ones")
    ap.add_argument("--tag", default="", help="domain id prefix, so ids stay unique across runs")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
