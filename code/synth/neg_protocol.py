"""Extract the buyer-side INTERFACE of the negotiation task from the public test file: the fixed system-prompt text around the
persona and situation, the option sets of the persona slots, the tool schemas and the engine message formats. Nothing about
any particular negotiation (products, prices, dialogue) is kept.

  python code/synth/neg_protocol.py --data bench/data/public_test_negotiation.jsonl.gz --out code/synth/neg_protocol.json
"""
import argparse
import collections
import gzip
import json
import re


def situation_of(sp):
    s = sp[sp.index("YOUR SITUATION"):]
    return json.loads(s[s.index("{"):])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in gzip.open(a.data, "rt", encoding="utf-8") if l.strip()]
    first = {}
    for r in rows:
        first.setdefault(r["negotiation"], r)
    prefixes, suffixes = collections.Counter(), collections.Counter()
    slots = [collections.Counter() for _ in range(7)]
    tools = None
    for r in first.values():
        sp = r["messages"][0]["content"]
        pre, rest = sp.split("<<<PERSONA_SECTION>>>\n", 1)
        persona, post = rest.split("<<<END_PERSONA_SECTION>>>", 1)
        prefixes[pre] += 1
        suffixes[post[:post.index("YOUR SITUATION")] + "YOUR SITUATION (private to you, fixed for this conversation):\n"] += 1
        sit = situation_of(sp)
        prod = next(c for c in sit["catalog"] if c["product_id"] == sit["acceptable_product_ids"][0])
        title = prod["spec"].split(" — ")[0]
        lines = persona.rstrip("\n").split("\n")
        lines[0] = lines[0].replace(f"({title})", "({title})").replace(prod["category"].lower(), "{category}")
        lines[5] = re.sub(r"buy exactly \d+ unit\(s\)", "buy exactly {qty} unit(s)", lines[5])
        for i, l in enumerate(lines):
            slots[i][l] += 1
        tools = tools or r["tools"]
    assert len(prefixes) == 1 and len(suffixes) == 1, "the fixed parts are expected to be identical in every record"
    spec = {
        "prefix": next(iter(prefixes)), "suffix": next(iter(suffixes)),
        "background": sorted(slots[0]), "knowledge": sorted(slots[1]), "pain": sorted(slots[2]), "style": sorted(slots[3]),
        "tone": sorted(slots[4]), "rules_line": next(iter(slots[5])), "think_line": next(iter(slots[6])),
        "tools": tools,
        "persona_markers": ["<<<PERSONA_SECTION>>>\n", "<<<END_PERSONA_SECTION>>>"],
        "first_state": {"phase": "negotiation", "turns_remaining_in_phase": 16},
        "buyer_ids": sorted({situation_of(r["messages"][0]["content"])["agent_id"] for r in first.values()}),
        "seller_ids": sorted({situation_of(r["messages"][0]["content"])["seller_id"] for r in first.values()}),
    }
    with open(a.out, "w") as f:
        json.dump(spec, f, indent=1, ensure_ascii=False)
    print({k: (len(v) if isinstance(v, list) else len(v) if isinstance(v, str) else v) for k, v in spec.items() if k != "tools"})


if __name__ == "__main__":
    main()
