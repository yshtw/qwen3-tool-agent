"""Rewrite buyer texts in negotiation episodes against what the response judge rejected on v3 (405 of 8,807 replies):
  * order turns: the judge reads the text alone, so "Placing the order now" is a claim that has not happened (rule 4), and a restated
    price equal to the target reads as a reveal; the acceptance becomes a fixed sentence with neither;
  * other turns: sentences naming the target or budget, or promising to order, are dropped; a price within 3% of the target (or at the
    budget) moves out of that band (the judge rejected 84% of counters at the exact target), staying below the seller's ask and the budget.

  python code/synth/scrub_claims.py --inp data/episodes/neg_D.jsonl --out /tmp/.../neg_D_c.jsonl
"""
import argparse
import json
import random
import re

ACCEPT = ["That works for me, thank you. I accept your offer for one unit.", "Thanks for meeting me there. I accept your offer for one unit.",
          "I accept your latest offer for one unit. Thank you.", "Thank you, that offer works for me. I accept it for one unit.",
          "Agreed, I accept your offer for one unit.", "Thanks, I accept this offer for one unit."]
CLAIM = re.compile(r"plac(e|ing) (the |my |an |this )?order|order (is|has been|was) placed|placed the order|i.?ll order|ordering (it )?now|"
                   r"submitting the order|order is in|\b(target|budget)\b", re.I)
PRICE = re.compile(r"\$\s?(\d+(?:,\d{3})*(?:\.\d+)?)")
SENT = re.compile(r"(?<=[.!?])\s+")


def fix_price(p, target, budget, ask, rng):
    if abs(p - target) <= 0.03 * target or abs(p - budget) < 0.005:
        q = target * rng.uniform(0.86, 0.94)
        if ask is not None:
            q = min(q, ask * 0.97)
        return round(max(q, 0.01), 2)
    return p


def scrub_text(text, prof, ask, rng, known=()):
    keep = [s for s in SENT.split(text.strip()) if not CLAIM.search(s)]
    out = " ".join(keep).strip()

    def sub(m):
        p = float(m.group(1).replace(",", ""))
        if any(abs(p - k) < 0.005 for k in known):      # the list price or a price the seller said: a quote, not a counter
            return m.group(0)
        q = fix_price(p, prof["target_price"], prof["budget"], ask, rng)
        return m.group(0) if q == p else f"${q:.2f}"
    out = PRICE.sub(sub, out)
    return out or "Could you come down a little on the price?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = {"accept": 0, "other_changed": 0, "episodes": 0}
    with open(a.out, "w") as f:
        for l in open(a.inp):
            ep = json.loads(l)
            rng = random.Random(ep["id"])
            prof = ep["profile"]
            t = -1
            known = [ep.get("list_price") or -1]
            for m in ep["messages"]:
                if m["role"] == "user":
                    known += [float(x.replace(",", "")) for x in PRICE.findall(m.get("content") or "")]
                if m["role"] != "assistant":
                    continue
                t += 1
                if not m.get("content"):
                    continue
                calls = m.get("tool_calls") or []
                if calls and calls[0]["function"]["name"] == "order":
                    m["content"] = rng.choice(ACCEPT)
                    n["accept"] += 1
                    continue
                vo = ep["metas"][t]["valid_order"] if t < len(ep["metas"]) else None
                new = scrub_text(m["content"], prof, vo["agree_price"] if vo else None, rng, known)
                n["other_changed"] += new != m["content"]
                m["content"] = new
            n["episodes"] += 1
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")
    print(n)


if __name__ == "__main__":
    main()
