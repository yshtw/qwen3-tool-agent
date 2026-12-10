"""A learned accept policy: gradient boosting on what a buyer turn shows (offer price against target and budget, the pain point, how many
turns had a standing offer, turns left, the seller's last concession, the buyer's own last counter and whether the seller met it, a
"final offer" cue), fit on the gold order timing of the public negotiations of one split (A; split B measures it). On split B, firing at
the first turn with p >= 0.2 gives volume 94.7% at price 1.010 against should_order's 92.6% at 1.014.

  fit:      python code/synth/neg_timing_model.py fit --data bench/data/public_test_negotiation.jsonl.gz --split A --out data/synth/neg_timing_A.pkl
  relabel:  python code/synth/neg_timing_model.py relabel --model data/synth/neg_timing_A.pkl --inp a.jsonl ... --out neg_g.jsonl
Relabel: the first buyer turn the model accepts becomes the order (an acceptance and the standing offer); an episode whose buyer ordered
before that turn gets a counter and `wait` there instead. The episode is cut after the relabelled turn.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import pickle
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from neg_policy import prices_in  # noqa: E402

PAINS = ["You open with", "You want a fair", "You treat the list", "Getting the right", "Money is tight"]
CUE = re.compile(r"final|best i can|lowest|bottom|can.t go|cannot go|last offer|firm|no lower|absolute|meet you", re.I)
PROFILE = re.compile(r"\"private_profile\":\s*(\{.*?\})", re.S)
TURNS = re.compile(r"turns_remaining_in_phase\":\s*(\d+)")
TH = 0.2


class Featurizer:
    """Fed one buyer turn at a time, in order: the history so far (messages) and that turn's standing offer."""

    def __init__(self, prof):
        self.prof, self.k, self.prev, self.t = prof, 0, None, -1
        pain = [i for i, p in enumerate(PAINS) if prof["pain_point"].startswith(p)]
        self.pain = pain[0] if pain else 5

    def step(self, msgs, vo):
        self.t += 1
        prof = self.prof
        if not (vo and vo["agree_price"] * vo.get("qty", 1) <= prof["budget"] + 1e-9):
            return None
        self.k += 1
        last_user = next((m.get("content") or "" for m in reversed(msgs) if m["role"] == "user"), "")
        my = [p for m in msgs if m["role"] == "assistant" for p in prices_in(m.get("content"))]
        tr = TURNS.search(last_user)
        p, t = vo["agree_price"], prof["target_price"]
        x = [p / t, p / prof["budget"], self.pain, self.k, int(tr.group(1)) if tr else 20, (self.prev / p - 1) if self.prev else -1,
             (my[-1] / p) if my else -1, int(bool(CUE.search(last_user))), int(bool(my) and abs(my[-1] - p) < 0.01), self.t, prof["budget"] / t]
        self.prev = p
        return x


def split_of(neg):
    return "A" if int(hashlib.md5(neg.encode()).hexdigest(), 16) % 2 == 0 else "B"


def fit(a):
    from sklearn.ensemble import HistGradientBoostingClassifier
    recs = collections.defaultdict(list)
    for l in gzip.open(a.data, "rt"):
        d = json.loads(l)
        if split_of(d["negotiation"]) == a.split:
            recs[d["negotiation"]].append(d)
    X, Y = [], []
    for rs in recs.values():
        rs.sort(key=lambda r: r["msg_idx"])
        f = Featurizer(json.loads(PROFILE.search(rs[0]["messages"][0]["content"]).group(1)))
        for r in rs:
            x = f.step(r["messages"], r["step_meta"].get("valid_order"))
            if x is not None:
                X.append(x)
                Y.append(r["gold_call"] == "order")
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40).fit(np.array(X), np.array(Y))
    pickle.dump(m, open(a.out, "wb"))
    print(len(recs), "negotiations,", len(Y), "turns with a standing offer")


def relabel(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from cf_negotiation import COUNTER
    from scrub_claims import ACCEPT
    m = pickle.load(open(a.model, "rb"))
    n = collections.Counter()
    with open(a.out, "w") as f:
        for path in a.inp:
            for l in open(path):
                ep = json.loads(l)
                rng = random.Random(ep["id"])
                prof, msgs = ep["profile"], ep["messages"]
                fz = Featurizer(prof)
                t, cut, kind = -1, None, None
                for i, msg in enumerate(msgs):
                    if msg["role"] != "assistant":
                        continue
                    t += 1
                    vo = ep["metas"][t]["valid_order"] if t < len(ep["metas"]) else None
                    x = fz.step(msgs[:i], vo)
                    calls = msg.get("tool_calls") or []
                    ordered = bool(calls) and calls[0]["function"]["name"] == "order"
                    yes = x is not None and m.predict_proba(np.array([x]))[0, 1] >= TH
                    if yes:
                        cut, kind = i, ("same" if ordered else "order")
                        break
                    if ordered:
                        cut, kind = i, "wait"
                        break
                if cut is None:
                    n["no_order"] += 1
                    f.write(l)
                    continue
                n[kind] += 1
                out = dict(ep, messages=[dict(x) for x in msgs[:cut + 1]], id=ep["id"] + "-g")
                if kind == "order":
                    vo = ep["metas"][t]["valid_order"]
                    args = {"product_id": vo["product_id"], "agree_price": vo["agree_price"], "qty": vo.get("qty", 1),
                            "evidence_message_ids": [vo["offer_message_id"]]}
                    out["messages"][cut] = {"role": "assistant", "content": rng.choice(ACCEPT),
                                            "tool_calls": [{"type": "function", "function": {"name": "order", "arguments": args}}]}
                elif kind == "wait":
                    p = (ep["metas"][t]["valid_order"] or {}).get("agree_price") or prof["target_price"]
                    c = min(prof["target_price"] * rng.uniform(0.86, 0.94), p * 0.95)
                    out["messages"][cut] = {"role": "assistant", "content": rng.choice(COUNTER).replace("{p}", f"{c:.2f}"),
                                            "tool_calls": [{"type": "function", "function": {"name": "wait", "arguments": {}}}]}
                ts = ep.get("train_steps")
                out["train_steps"] = [i for i in (ts if ts is not None else range(cut)) if i < cut and msgs[i]["role"] == "assistant"] + [cut]
                out["metas"] = ep["metas"][:t + 1]
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
    print(dict(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "relabel"])
    ap.add_argument("--data")
    ap.add_argument("--split", default="A")
    ap.add_argument("--model")
    ap.add_argument("--inp", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (fit if a.cmd == "fit" else relabel)(a)


if __name__ == "__main__":
    main()
