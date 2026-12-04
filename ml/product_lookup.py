"""Barcode lookup for the food-group, Yuka-score and diet/allergy models.

All model predictions are pre-computed in data/product_predictions.csv.gz
(532,781 products sold in US/UK/CA/AU/IE/NZ), so a lookup is a dictionary
read: well under a second per product once the table is loaded (~8 s, once).

Usage
-----
    from ml.product_lookup import ProductLookup
    db = ProductLookup()                      # loads the table once
    db.lookup("0000111301263")                # -> dict, or None if barcode unknown
    db.check("0000111301263", ["vegan", "peanut"])   # safe / not safe / unknown per restriction
    db.alternatives("0000111301263", ["dairy"], n=3)  # better-scored safe products, same food group

Values
------
us           : 1 if Open Food Facts lists the product as sold in the US (only these are recommended)
food_group   : one of 38 Open Food Facts food groups, or "unknown"
yuka_score   : 0-100 (higher = healthier), or None when the model was not confident
restrictions : "safe" / "not safe" / "unknown" (= tell the user to check the label)
*_source     : "original" (from Open Food Facts / Yuka data) or "model" (our prediction)
"""
from __future__ import annotations

import csv
import gzip
import os
import re
from collections import defaultdict

from .live_rules import ANY_ALLERGEN, allergen_hits, name_diet_rules

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "product_predictions.csv.gz")
# Depth of each category in the Open Food Facts category tree (1 = top level, e.g. en:spreads;
# 5 = en:cocoa-and-hazelnuts-spreads). Built from taxonomies/food/categories.txt in openfoodfacts-server.
DEPTH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "category_depth.json")

ATTRIBUTE_TAG = re.compile(r"^en:(frozen|fresh|canned|dried|refrigerated|chilled|organic|plant-based|non-|"
                           r"products-for-specific-diets|foods-to-be|ready-made|meals)")

RESTRICTIONS = [
    "vegan", "vegetarian", "pescetarian",            # lifestyle diets
    "dairy", "gluten", "soy", "egg", "tree_nut",     # allergies / intolerances
    "peanut", "sesame", "fish", "shellfish",
]


class ProductLookup:
    def __init__(self, path: str = DATA, depth_path: str = DEPTH):
        import json
        with open(depth_path, encoding="utf-8") as f:
            self.depth: dict[str, int] = json.load(f)
        self.products: dict[str, dict] = {}
        self.by_group: dict[str, list[dict]] = defaultdict(list)
        self.by_category: dict[str, list[dict]] = defaultdict(list)   # Open Food Facts category tag -> products
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                s = row.get("yuka_score")
                row["yuka_score"] = float(s) if s not in (None, "", "unknown") else None
                row["categories"] = [t for t in (row.get("categories") or "").split(",") if t]
                # Sanity check: an allergen in the product's own name or brand (e.g. "Peanut Butter Spread") beats a
                # "safe" that came from an incomplete ingredient list -> "unknown" (check the label).
                # Swaps only use "safe" products, so these are never recommended for that restriction.
                name = f'{row.get("product_name") or ""} {row.get("brands") or ""}'.lower()
                row["name_check"] = []
                # gummy candy / marshmallows: gelatin unless labelled vegan (Marc's rule), so never a vegan swap
                for k, (v, _why, strong) in name_diet_rules(row.get("product_name") or "").items():
                    if strong and not v and row.get(k) == "safe":
                        row[k] = "not safe"
                        row["name_check"].append(k)
                if ANY_ALLERGEN.search(name):
                    for k in allergen_hits(name):
                        if row.get(k) == "safe":
                            row[k] = "unknown"
                            row["name_check"].append(k)
                code = row["code"]
                self.products[code] = row
                self.products.setdefault(code.lstrip("0"), row)   # accept barcodes without leading zeros
                if row["yuka_score"] is not None and row.get("us") == "1":
                    if row["food_group"] != "unknown":
                        self.by_group[row["food_group"]].append(row)
                    for tag in row["categories"]:
                        self.by_category[tag].append(row)
        for index in (self.by_group, self.by_category):
            for rows in index.values():
                rows.sort(key=lambda r: r["yuka_score"], reverse=True)

    def lookup(self, barcode: str) -> dict | None:
        barcode = str(barcode).strip()
        row = self.products.get(barcode) or self.products.get(barcode.lstrip("0"))
        if row is None:
            return None
        return {
            "code": row["code"],
            "product_name": row["product_name"],
            "brands": row["brands"],
            "food_group": row["food_group"],
            "food_group_source": row["food_group_source"],
            "yuka_score": row["yuka_score"],
            "yuka_source": row["yuka_source"],
            "restrictions": {r: row[r] for r in RESTRICTIONS},
            "sold_in_us": row.get("us") == "1",
            "categories": row["categories"],
            "name_check": row["name_check"],   # restrictions set to "unknown" because the name names the allergen
        }

    def check(self, barcode: str, restrictions: list[str]) -> dict | None:
        """Status of each restriction the user chose. Unknown barcode -> None."""
        p = self.lookup(barcode)
        if p is None:
            return None
        bad = [r for r in restrictions if r not in RESTRICTIONS]
        if bad:
            raise ValueError(f"unknown restriction(s) {bad}; choose from {RESTRICTIONS}")
        return {r: p["restrictions"][r] for r in restrictions}

    def alternatives(self, barcode: str, restrictions: list[str] | None = None, n: int = 3) -> list[dict]:
        """Top-n products sold in the US, in the same food group, with a higher Yuka
        score, that are 'safe' for every restriction given. Empty list if nothing qualifies.

        Uses the deepest category level the product has: its Open Food Facts category
        tags are tried from the deepest in the category tree (e.g. en:cocoa-and-hazelnuts-spreads)
        up to the top level (e.g. en:spreads), and the first level with ANY qualifying substitute wins. Up to n
        are returned from that level only, so it can be 1 or 2. Only if no category level
        has a substitute does it fall back to the whole food group. Each result says which
        category it matched on ("matched_on").

        Works the same whether or not the product itself is safe for the user: it always
        looks for healthier options."""
        p = self.lookup(barcode)
        if p is None:
            return []
        return self.alternatives_for(p, restrictions, n)

    def alternatives_for(self, p: dict, restrictions: list[str] | None = None, n: int = 3) -> list[dict]:
        """Same as alternatives(), for a product given as a dict (code, food_group, yuka_score,
        categories). Used for products predicted live from a store page."""
        restrictions = restrictions or []
        base = p["yuka_score"] if p["yuka_score"] is not None else -1
        group = p["food_group"]          # "unknown" -> subcategories only, no food-group check

        def pick(pool):
            out, seen = [], set()
            for row in pool:
                if row["yuka_score"] <= base:
                    break                               # sorted high -> low
                if row["code"] == p["code"] or (group != "unknown" and row["food_group"] != group):
                    continue
                same = ((row["product_name"] or "").strip().lower(), (row["brands"] or "").strip().lower())
                if same in seen:                        # one swap per product, not per barcode/pack size
                    continue
                if all(row[r] == "safe" for r in restrictions):
                    seen.add(same)
                    out.append(row)
                    if len(out) == n:
                        break
            return out

        # only real taxonomy categories; with no food group, skip top-level ones like en:snacks
        min_depth = 2 if group == "unknown" else 1
        # "what it is" categories (en:meat-analogues) come before "how it is sold" ones
        # (en:frozen-plant-based-foods-mixes), however deep those are
        tags = sorted((t for t in p["categories"]
                       if t in self.by_category and self.depth.get(t, 0) >= min_depth and t != "en:undefined"),
                      key=lambda t: (bool(ATTRIBUTE_TAG.match(t)), -self.depth.get(t, 0), len(self.by_category[t])))
        best, best_on = [], group
        for tag in tags:
            found = pick(self.by_category[tag])
            if found:
                best, best_on = found, tag
                break
        if not best and group != "unknown":
            best = pick(self.by_group[group])
        result = []
        for row in best:
            alt = self.lookup(row["code"])
            alt["matched_on"] = best_on
            result.append(alt)
        return result

if __name__ == "__main__":
    import json, sys, time
    t = time.time(); db = ProductLookup(); print(f"loaded {len(db.products):,} keys in {time.time()-t:.1f}s")
    code = sys.argv[1] if len(sys.argv) > 1 else "0000111301263"
    t = time.time()
    print(json.dumps({"product": db.lookup(code),
                      "check": db.check(code, ["vegan", "dairy", "peanut"]),
                      "alternatives": db.alternatives(code, ["dairy"])}, indent=1))
    print(f"lookup + alternatives in {time.time()-t:.3f}s")
