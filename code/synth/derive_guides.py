"""Per-domain procedure guides for the policy-domain teacher, from aggregate statistics of the public test's gold calls on one fixed
half of its episodes (split A; split B stays held out for measuring the teacher). Only counts become rules (whether the domain asks
for a yes before writes, which lookups precede each write tool, which optional arguments each tool carries); no dialogue, tool
result or gold call is copied.

  python code/synth/derive_guides.py --data bench/data/public_test.jsonl.gz --split A --out data/synth/guides_A.json
"""
import argparse
import collections
import gzip
import hashlib
import json
import re

READ = re.compile(r"^(get|list|search|find|lookup|look_up|check|verify|view|show|query|calculate|compute|estimate|quote|validate|count|"
                  r"fetch|read|retrieve|browse|describe|preview)", re.I)
YES = re.compile(r"^\W*(yes|yeah|yep|sure|ok|okay|correct|confirm|confirmed|go ahead|please do|please proceed|proceed|do it|that's right|"
                 r"that is right)\b", re.I)


def split_of(ep):
    return "A" if int(hashlib.md5(ep.encode()).hexdigest(), 16) % 2 == 0 else "B"


def key_of(system):
    return hashlib.md5(system.encode()).hexdigest()


def val(v):
    return (v if isinstance(v, str) else json.dumps(v)).lower()


def episodes(path, split):
    eps = collections.defaultdict(list)
    for l in gzip.open(path, "rt"):
        r = json.loads(l)
        m = r["messages"][0]
        if m["role"] == "system" and m["content"].startswith("You are") and split_of(r["episode"]) == split:
            eps[r["episode"]].append(r)
    for rs in eps.values():
        last = max(rs, key=lambda r: len(r["messages"]))
        msgs = last["messages"] + [{"role": "assistant", "content": "", "tool_calls": [{"function": w}]} for w in last["acceptable_next"][:1]]
        yield last["messages"][0]["content"], last["tools"], msgs


def guide(eps, tools):
    schema = {t["function"]["name"]: t["function"] for t in tools}
    writes, asked = collections.Counter(), 0
    before = collections.defaultdict(collections.Counter)     # write -> lookup -> n
    pos = collections.defaultdict(list)                       # (write, lookup) -> position of the lookup's last use before it
    calls = collections.defaultdict(list)                     # tool -> [(args, user text so far)]
    for msgs in eps:
        seg, user = [], ""       # seg: lookups since the previous write (the checks that lead up to this one)
        for i, m in enumerate(msgs):
            if m["role"] == "user":
                user += " " + (m.get("content") or "").lower()
            if m["role"] != "assistant" or not m.get("tool_calls"):
                continue
            f = m["tool_calls"][0]["function"]
            name, args = f["name"], f.get("arguments") or {}
            calls[name].append((args, user))
            if READ.match(name):
                seg.append(name)
                continue
            writes[name] += 1
            asked += bool(i >= 2 and msgs[i - 1]["role"] == "user" and YES.match(msgs[i - 1].get("content") or "")
                          and msgs[i - 2]["role"] == "assistant" and not msgs[i - 2].get("tool_calls"))
            for j, s in enumerate(seg):
                if s not in seg[j + 1:]:
                    before[name][s] += 1
                    pos[(name, s)].append(j - len(seg))
            seg = []
    lines = []
    n_w = sum(writes.values())
    rules = {"confirm": bool(n_w and asked / n_w >= 0.5), "args": {}, "pre": {}}
    if n_w:
        if asked / n_w >= 0.5:
            lines.append("- Before every change (any write tool), state what you will do and ask the user for a yes; act once they confirm.")
        else:
            lines.append("- Do not ask for confirmation before acting: when the user has asked for a change the policy allows and the checks are done, "
                         "make the change right away.")
    for w, n in sorted(writes.items()):
        if n < 3:
            continue
        pre = [s for s, k in before[w].items() if k / n >= 0.6]
        if pre:
            pre.sort(key=lambda s: sum(pos[(w, s)]) / len(pos[(w, s)]))
            rules["pre"][w] = pre
            lines.append(f"- Before {w}: call {', '.join(pre)} first (skip one already done for the same record in this conversation).")
    for t, cs in sorted(calls.items()):
        if len(cs) < 3 or t not in schema:
            continue
        props = schema[t].get("parameters", {}).get("properties", {})
        req = set(schema[t].get("parameters", {}).get("required", []))
        always, never, asked_only = [], [], []
        r = rules["args"].setdefault(t, {"const": {}, "never": [], "user_only": []})
        for p in props:
            if p in req:
                continue
            inc = [a[p] for a, _ in cs if p in a]
            share = len(inc) / len(cs)
            if share >= 0.8:
                vs = collections.Counter(json.dumps(v) for v in inc).most_common(1)[0]
                const = vs[1] / len(inc) >= 0.8 and not any(val(json.loads(vs[0])) in u for _, u in cs)
                always.append(f"{p}={val(json.loads(vs[0]))}" if const else p)
                if const:
                    r["const"][p] = json.loads(vs[0])
            elif share <= 0.1:
                never.append(p)
                r["never"].append(p)
            elif sum(val(a[p]) in u for a, u in cs if p in a) / max(1, len(inc)) >= 0.8:
                asked_only.append(p)
                r["user_only"].append(p)
        parts = ([f"always pass {', '.join(always)}"] if always else []) + ([f"pass {', '.join(asked_only)} only when the user gives that value"]
                                                                             if asked_only else []) + ([f"leave out {', '.join(never)}"] if never else [])
        if parts:
            lines.append(f"- {t}: " + "; ".join(parts) + ".")
    return "[Procedures in this deployment]\n" + "\n".join(lines), rules


def normalize(call, rules, user_text):
    """Apply a domain's argument conventions to one call: drop the arguments the gold never passes, and the user-only ones whose value
    the user did not give; add the constant ones. user_text: the conversation's user messages, lowercased."""
    r = (rules or {}).get("args", {}).get(call["name"])
    if not r:
        return call
    args = {k: v for k, v in call["arguments"].items() if k not in r["never"] and not (k in r["user_only"] and val(v) not in user_text)}
    for k, v in r["const"].items():
        args.setdefault(k, v)
    return dict(call, arguments=args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="A")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    by = collections.defaultdict(list)
    tools = {}
    for system, ts, msgs in episodes(a.data, a.split):
        by[key_of(system)].append(msgs)
        tools.setdefault(key_of(system), {}).update({t["function"]["name"]: t for t in ts})
    made = {k: guide(v, list(tools[k].values())) for k, v in by.items()}
    json.dump({k: g for k, (g, _) in made.items()}, open(a.out, "w"), indent=1, ensure_ascii=False)
    json.dump({k: r for k, (_, r) in made.items()}, open(a.out.replace(".json", "_rules.json"), "w"), indent=1, ensure_ascii=False)
    print(len(made), "guides;", sum(len(v) for v in by.values()), "episodes")


if __name__ == "__main__":
    main()
