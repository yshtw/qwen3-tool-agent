"""Cut synthetic tool episodes at the first call whose identifier-like argument was never seen in the conversation.

An identifier-like value is a one-word string with a digit or an "@" (ids, emails, phone numbers); free text and ISO dates/times are
exempt, since the teacher legitimately writes summaries and normalizes "July 21, 1995". It must appear, case-insensitively (phone
numbers: digits only), in the system prompt, a user message or an earlier tool result; otherwise the teacher made it up, and training
on that step teaches the student to invent ids. The episode keeps everything before that call (still valid training steps) when at least one call survives.

  python code/synth/ground_filter.py --inp data/episodes/syn_L1.jsonl --out data/episodes/syn_L1_g.jsonl
"""
import argparse
import json
import re


DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:?\d{2})?)?$|^\d{1,2}:\d{2}$")
PHONE = re.compile(r"^\+?[\d\s().-]{7,}$")


def idlike(v):
    return (isinstance(v, str) and len(v) >= 3 and not re.search(r"\s", v) and bool(re.search(r"[\d@]", v))
            and not DATE.match(v) and not re.fullmatch(r"-?\d+(\.\d+)?", v))


def grounded(v, seen, seen_digits):
    if PHONE.match(v):
        return re.sub(r"\D", "", v)[-10:] in seen_digits
    return v.lower() in seen


def flat(v):
    if isinstance(v, dict):
        for x in v.values():
            yield from flat(x)
    elif isinstance(v, list):
        for x in v:
            yield from flat(x)
    else:
        yield v


def first_ungrounded(msgs, tools=None):
    """Index of the first assistant message with an ungrounded identifier-like argument, or None. Tool schemas count as seen (enums)."""
    seen, seen_digits = json.dumps(tools or [], ensure_ascii=False).lower(), ""
    for i, m in enumerate(msgs):
        if m["role"] == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                for v in flat(tc["function"]["arguments"]):
                    if idlike(v) and not grounded(v, seen, seen_digits):
                        return i
        if m["role"] in ("system", "user", "tool"):
            seen += "\n" + (m.get("content") or "").lower()
            seen_digits += "|" + re.sub(r"\D", "", m.get("content") or "")
    return None


def ungrounded(msgs, tools, calls):
    """Identifier-like argument values of `calls` (dicts with "arguments") that the conversation `msgs` never showed."""
    seen = json.dumps(tools or [], ensure_ascii=False).lower() + "".join("\n" + (m.get("content") or "").lower()
                                                                       for m in msgs if m["role"] in ("system", "user", "tool"))
    digits = "|".join(re.sub(r"\D", "", m.get("content") or "") for m in msgs if m["role"] in ("system", "user", "tool"))
    return [v for c in calls for v in flat(c["arguments"]) if idlike(v) and not grounded(v, seen, digits)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    stats = {"clean": 0, "cut": 0, "dropped": 0}
    with open(a.out, "w") as f:
        for l in open(a.inp):
            ep = json.loads(l)
            i = first_ungrounded(ep["messages"], ep.get("tools"))
            if i is not None:
                ep = dict(ep, messages=ep["messages"][:i], cut_ungrounded=True)
                if not any(m.get("tool_calls") for m in ep["messages"]):
                    stats["dropped"] += 1
                    continue
            stats["cut" if i is not None else "clean"] += 1
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
