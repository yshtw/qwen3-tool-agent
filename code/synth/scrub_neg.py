"""Rewrite buyer texts that name the private target price or budget (neg_policy.leaks) to a nearby different price.

The judge rejects nearly every such reply, and the student copies the habit (v2 named the target in ~10% of its replies). Only the buyer's
text changes: order calls use the seller's offer, never these amounts, so every order stays valid.

  python code/synth/scrub_neg.py --inp data/episodes/neg_A_rt.jsonl --out data/episodes/neg_A_rs.jsonl
"""
import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neg_policy import leaks  # noqa: E402


def scrub(text, profile, rng):
    bad = {round(profile["target_price"], 2), round(profile["budget"], 2)}

    def sub(m):
        s = m.group(0)
        v = float(re.sub(r"[^\d.]", "", s))
        if round(v, 2) not in bad:
            return s
        new = v
        while round(new, 2) in bad:
            new = round(profile["target_price"] * rng.uniform(0.90, 0.97), 2)
        return ("$" if s.lstrip().startswith("$") else "") + f"{new:.2f}"

    return re.sub(r"\$\s?\d[\d,]*(?:\.\d+)?|\d[\d,]*\.\d\d", sub, text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = fixed = left = 0
    with open(a.out, "w") as f:
        for l in open(a.inp):
            ep = json.loads(l)
            rng = random.Random(ep.get("id", n))
            for m in ep["messages"]:
                if m["role"] == "assistant" and leaks(m.get("content"), ep["profile"]):
                    m["content"] = scrub(m["content"], ep["profile"], rng)
                    fixed += 1
                    left += leaks(m["content"], ep["profile"])
            n += 1
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
    print(f"episodes {n}, texts rewritten {fixed}, still leaking {left}")


if __name__ == "__main__":
    main()
