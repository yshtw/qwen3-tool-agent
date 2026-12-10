"""Product pool for the negotiation simulator from Amazon Reviews 2023 metadata (McAuley Lab, Beauty_and_Personal_Care, the
category the test catalog is drawn from; All_Beauty holds none of its products): priced items with a title, brand and description.
The catalog's `type`/category is Amazon's leaf category (`categories[-1]`), as in the test. ASINs in the public test are excluded.

  python code/synth/products.py --meta datasets/amazon2023/raw/meta_categories/meta_Beauty_and_Personal_Care.jsonl \
      --exclude bench/data/public_test_negotiation.jsonl.gz --out data/synth/products.jsonl
"""
import argparse
import ast
import collections
import gzip
import json
import re


def as_list(v):
    if isinstance(v, list):
        return v
    try:
        x = ast.literal_eval(v) if isinstance(v, str) else []
        return x if isinstance(x, list) else []
    except (ValueError, SyntaxError):
        return []


def clean(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--exclude", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-category", type=int, default=400)
    a = ap.parse_args()
    excl = set()
    for l in gzip.open(a.exclude, "rt", encoding="utf-8"):
        excl |= set(re.findall(r"\bB0[0-9A-Z]{8}\b", l))
    per_cat = collections.Counter()
    n = 0
    with open(a.out, "w") as f:
        for l in open(a.meta):
            r = json.loads(l)
            try:
                price = float(r.get("price"))
            except (TypeError, ValueError):
                continue
            cats = r.get("categories") or []
            if len(cats) < 2 or not (1.0 <= price <= 120) or r["parent_asin"] in excl:
                continue
            cat = clean(cats[-1])
            title = clean(r.get("title") or "")
            brand = clean((r.get("details") or {}).get("Brand") or r.get("store") or "")
            desc = clean(" ".join(as_list(r.get("description")) + as_list(r.get("features"))).replace("Description ", "", 1))
            if not title or not brand or len(desc) < 80 or len(title) > 160 or per_cat[cat] >= a.max_per_category:
                continue
            per_cat[cat] += 1
            f.write(json.dumps({"product_id": r["parent_asin"], "title": title, "brand": brand, "list_price": round(price, 2),
                                "rating": r.get("average_rating") or 4.2, "description": desc, "category": cat,
                                "path": cats}, ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} products in {len(per_cat)} categories; excluded test asins {len(excl)}")


if __name__ == "__main__":
    main()
