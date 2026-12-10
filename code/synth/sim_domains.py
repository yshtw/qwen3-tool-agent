"""Stages 2-3 of the policy-domain synthesis: user scenarios per domain, then simulated conversations
(user simulator <-> teacher assistant <-> the domain's executable tools). The saved episode keeps only the domain's own system
prompt; the teacher's extra operating notes are not part of the training data. Parallel calls are split into one call per
assistant message, each followed by its result (the test's convention).

  python code/synth/sim_domains.py --domains data/synth/domains.jsonl --out data/episodes/syn.jsonl --per-domain 24
"""
import argparse
import asyncio
import copy
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from domains import load_tools_class, run_call  # noqa: E402
from derive_guides import YES, key_of, normalize  # noqa: E402
from ground_filter import ungrounded  # noqa: E402
from llm import Pool, tool_calls_of  # noqa: E402

NOTES = """[Operating notes for this deployment - follow them, never mention them]
- Call at most one tool per message, then wait for its result.
- Do what the policy requires first (e.g. identity verification) before reading or changing records.
- Use lookup tools to get the ids and facts you need; never guess ids, amounts or dates.
- When the policy allows the user's request and you have what you need, perform it right away: call the write tool in this same turn instead of first summarising it or asking "shall I proceed?". Ask for confirmation only if the policy explicitly requires it, and once the user has confirmed, act.
- Do not re-fetch a record whose details are already in the conversation; look up only what you still need.
- If the policy forbids the request or verification fails, do not call further tools for it: explain briefly and offer the hand-off the policy names.
- After the tool results, reply to the user concisely with the concrete facts (ids, dates, amounts, statuses) taken from the results."""

SCEN = """Here is an assistant environment.

SYSTEM PROMPT:
{system}

TOOLS:
{tools}

DATABASE:
{db}

Write {n} diverse user scenarios as a JSON list. Each scenario: {{"persona": "...", "user_facts": {{...the details the user knows, e.g. ids, emails, last-4 digits; they must match the database unless the scenario is about failing verification...}}, "goals": ["first request", "optional second request", ...], "style": "terse | chatty | formal | anxious | upset | non-native speaker | in a hurry", "info_upfront": true/false, "note": "allowed / should be refused because ... / needs clarification because ..."}}.
Cover every tool; most scenarios should end in successful write actions or lookups the policy allows (often needing several lookups first, e.g. finding an id by name), but also include: requests the policy forbids, failed verification (wrong email or digits), ambiguous names needing disambiguation, staff actions with a valid and with an invalid staff id, two or three requests in one session, and requests outside the assistant's scope. Output only the JSON list."""

USER = """You are role-playing a person who contacts the assistant of {org} by chat.
Persona: {persona}
What you know: {facts}
Your goals, in order: {goals}
Writing style: {style}
{upfront}
Rules: write only your next chat message (1-3 sentences, natural, no role labels). Pursue the goals one after another. Answer questions the assistant asks using what you know; if you do not know something, say so. If the assistant asks you to confirm an action, confirm it. Do not invent ids you were not given. When every goal has been handled (done or refused), write a short closing line followed by ###STOP###."""


def oa_messages(msgs, system_override):
    """Our episode messages -> OpenAI chat messages (ids for tool calls)."""
    out, k = [], 0
    for m in msgs:
        if m["role"] == "system":
            out.append({"role": "system", "content": system_override})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                k += 1
                tcs.append({"id": f"call_{k}", "type": "function", "function": {"name": tc["function"]["name"],
                                                                               "arguments": json.dumps(tc["function"]["arguments"], ensure_ascii=False)}})
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": f"call_{k}", "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def transcript(msgs):
    lines = []
    for m in msgs:
        if m["role"] == "user":
            lines.append("YOU: " + m["content"])
        elif m["role"] == "assistant" and not m.get("tool_calls") and m.get("content"):
            lines.append("ASSISTANT: " + m["content"])
    return "\n".join(lines) or "(no messages yet: write your first message)"


def splice_pauses(msgs, tools):
    """Drop "assistant asks -> user just says yes" pairs before a call (domains whose gold does not confirm): the gold makes that call
    straight after the previous result, which is the must-call step the test scores."""
    out, i = [], 0
    while i < len(msgs):
        m = msgs[i]
        if (m["role"] == "assistant" and not m.get("tool_calls") and 0 < i and i + 2 < len(msgs) and msgs[i - 1]["role"] in ("tool", "user")
                and msgs[i + 1]["role"] == "user" and YES.match(msgs[i + 1]["content"] or "") and len(msgs[i + 1]["content"].split()) <= 12
                and msgs[i + 2].get("tool_calls")
                and not ungrounded(out, tools, [{"arguments": tc["function"]["arguments"]} for tc in msgs[i + 2]["tool_calls"]])):
            i += 2
            continue
        out.append(m)
        i += 1
    return out


def clean_text(t):
    t = (t or "").split("</think>")[-1].strip()
    return re.sub(r"\n{3,}", "\n\n", t)


async def simulate(pool, dom, scen, rng, max_turns=8, max_calls=10, notes=NOTES, guides=None, rules=None):
    Tools = load_tools_class(dom["code"])
    inst = Tools(copy.deepcopy(dom["db"]), dom["now"])
    names = {t["function"]["name"] for t in dom["tools"]}
    org = dom["design"].get("org_name", "the organization")
    msgs = [{"role": "system", "content": dom["system_prompt"]}]
    gk = key_of(dom["system_prompt"])
    rules = (rules or {}).get(gk, {})
    teacher_sys = dom["system_prompt"] + "\n\n" + notes + ("\n" + guides[gk] if guides and gk in guides else "")
    upfront = "Put your identifying details in your first message." if scen.get("info_upfront") else "Give identifying details only when asked."
    usr_sys = USER.format(org=org, persona=scen.get("persona", ""), facts=json.dumps(scen.get("user_facts", {}), ensure_ascii=False),
                          goals=json.dumps(scen.get("goals", []), ensure_ascii=False), style=scen.get("style", "plain"), upfront=upfront)
    for _ in range(max_turns):
        u = await pool.text([{"role": "system", "content": usr_sys}, {"role": "user", "content": "Conversation so far:\n" + transcript(msgs)
                                                                       + "\n\nWrite your next message."}], temperature=0.8, max_tokens=300)
        if u is None:
            return None, "user_llm"
        stop = "###STOP###" in u
        u = clean_text(u.replace("###STOP###", ""))
        if not u:
            break
        msgs.append({"role": "user", "content": u})
        for k in range(max_calls + 1):
            note = []     # teacher-only, never stored: a made-up id would teach the student to invent ids
            user_text = " ".join(m["content"] for m in msgs if m["role"] == "user").lower()
            done = {tc["function"]["name"] for m in msgs if m.get("tool_calls") for tc in m["tool_calls"]}
            for attempt in range(4):
                ch = await pool.chat(oa_messages(msgs, teacher_sys) + note, tools=dom["tools"], temperature=0.3, max_tokens=3000)
                if ch is None:
                    return None, "assistant_llm"
                calls = [normalize(c, rules, user_text) if isinstance(c["arguments"], dict) else c for c in tool_calls_of(ch)]
                bad = ungrounded(msgs, dom["tools"], [c for c in calls if isinstance(c["arguments"], dict)])
                if bad:
                    note = [{"role": "user", "content": f"(simulator note) {bad[0]!r} appears nowhere in the conversation. Never guess ids, emails "
                             "or numbers: ask the user for it, or look it up with a tool first."}]
                    continue
                miss = [x for x in rules.get("pre", {}).get(calls[0]["name"], []) if x not in done] if calls else []
                if miss and attempt < 3:        # the domain's procedure: these lookups come before this write
                    note = [{"role": "user", "content": f"(simulator note) Before {calls[0]['name']}, the procedures require {', '.join(miss)}. "
                             f"Call {miss[0]} first."}]
                    continue
                break
            else:
                return None, "ungrounded"
            if calls and k < max_calls:
                for c in calls:
                    if c["name"] not in names or not isinstance(c["arguments"], dict):
                        return None, "bad_call"
                    out, err = run_call(inst, c["name"], c["arguments"])
                    if err:
                        return None, "tool_exception"
                    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]})
                    msgs.append({"role": "tool", "name": c["name"], "content": json.dumps(out, ensure_ascii=False)})
                continue
            text = clean_text(ch.message.content)
            if not text:
                return None, "empty_reply"
            msgs.append({"role": "assistant", "content": text})
            break
        if stop:
            break
    if not any(m.get("tool_calls") for m in msgs):
        return None, "no_calls"
    if rules and not rules.get("confirm"):
        msgs = splice_pauses(msgs, dom["tools"])
    return msgs, None


async def main_async(a):
    doms = [json.loads(l) for l in open(a.domains)]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)["id"] for l in open(a.out)}
    pool = Pool(concurrency=a.concurrency)
    notes = open(a.notes_file).read().strip() if a.notes_file else NOTES
    guides = json.load(open(a.guides)) if a.guides else None
    rules = json.load(open(a.guides.replace(".json", "_rules.json"))) if a.guides else None
    out = open(a.out, "a")
    stats = {}
    # at most `concurrency` live conversations: a conversation waiting behind thousands of queued calls outlives the
    # teacher's prompt cache (5 min on the Claude API) and pays a full cache write every turn
    live = asyncio.Semaphore(a.concurrency)

    async def one_domain(d):
        scens = await pool.json([{"role": "user", "content": SCEN.format(system=d["system_prompt"], tools=json.dumps(d["tools"], ensure_ascii=False),
                                                                          db=json.dumps(d["db"], ensure_ascii=False)[:30000], n=a.per_domain) + (f"\nVariation {a.round}: pick personas, goals and edge cases a first draft would not." if a.round else "")}],
                                temperature=0.8, max_tokens=12000)
        if not isinstance(scens, list):
            stats["scenarios"] = stats.get("scenarios", 0) + 1
            return

        async def one(j, sc):
            eid = f"syn-{d['domain_id']}-{a.round + '-' if a.round else ''}{j:03d}"
            if eid in done or not isinstance(sc, dict):
                return
            try:
                async with live:
                    msgs, why = await simulate(pool, d, sc, random.Random(j), notes=notes, guides=guides, rules=rules)
            except Exception as e:  # noqa: BLE001
                msgs, why = None, "exc " + type(e).__name__
            if msgs:
                out.write(json.dumps({"id": eid, "source": "syn", "family": "syn", "domain_id": d["domain_id"], "scenario": sc,
                                      "messages": msgs, "tools": d["tools"]}, ensure_ascii=False) + "\n")
                out.flush()
            stats[why or "ok"] = stats.get(why or "ok", 0) + 1

        await asyncio.gather(*[one(j, sc) for j, sc in enumerate(scens)])
        print(d["domain_id"], dict(stats), flush=True)

    await asyncio.gather(*[one_domain(d) for d in doms])
    print("final:", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-domain", type=int, default=24)
    ap.add_argument("--round", default="", help="tag for another round of scenarios on the same domains (new episode ids)")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--notes-file", default="", help="teacher operating notes instead of NOTES")
    ap.add_argument("--guides", default="", help="per-domain procedure guides (derive_guides.py; *_rules.json beside it): appended to the "
                    "teacher prompt, argument conventions applied, preconditions enforced, confirmation pauses spliced out")
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == "__main__":
    main()
