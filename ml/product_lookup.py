"""Barcode lookup for the food-group, Yuka-score and diet/allergy models.

All model predictions are pre-computed in data/product_predictions.csv.gz
(532,781 products sold in US/UK/CA/AU/IE/NZ), so a lookup is a dictionary
read: well under a second per product once the table is loaded (~5-10 s, once).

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
from collections import defaultdict

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "product_predictions.csv.gz")

RESTRICTIONS = [
    "vegan", "vegetarian", "pescetarian",            # lifestyle diets
    "dairy", "gluten", "soy", "egg", "tree_nut",     # allergies / intolerances
    "peanut", "sesame", "fish", "shellfish",
]


class ProductLookup:
    def __init__(self, path: str = DATA):
        self.products: dict[str, dict] = {}
        self.by_group: dict[str, list[dict]] = defaultdict(list)
        with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                s = row.get("yuka_score")
                row["yuka_score"] = float(s) if s not in (None, "", "unknown") else None
                code = row["code"]
                self.products[code] = row
                self.products.setdefault(code.lstrip("0"), row)   # accept barcodes without leading zeros
                if row["food_group"] != "unknown" and row["yuka_score"] is not None and row.get("us") == "1":
                    self.by_group[row["food_group"]].append(row)
        for rows in self.by_group.values():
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
        score, that are 'safe' for every restriction given. Empty list if nothing qualifies."""
        restrictions = restrictions or []
        p = self.lookup(barcode)
        if p is None or p["food_group"] == "unknown":
            return []
        base = p["yuka_score"] if p["yuka_score"] is not None else -1
        out = []
        for row in self.by_group[p["food_group"]]:
            if row["yuka_score"] <= base:
                break                                   # sorted high -> low
            if row["code"] == p["code"]:
                continue
            if all(row[r] == "safe" for r in restrictions):
                out.append(self.lookup(row["code"]))
                if len(out) == n:
                    break
        return out


if __name__ == "__main__":
    import json, sys, time
    t = time.time(); db = ProductLookup(); print(f"loaded {len(db.products):,} keys in {time.time()-t:.1f}s")
    code = sys.argv[1] if len(sys.argv) > 1 else "0000111301263"
    t = time.time()
    print(json.dumps({"product": db.lookup(code),
                      "check": db.check(code, ["vegan", "dairy", "peanut"]),
                      "alternatives": db.alternatives(code, ["dairy"])}, indent=1))
    print(f"lookup + alternatives in {time.time()-t:.3f}s")
