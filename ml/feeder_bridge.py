"""Connects the ML predictions to food_db_adapter.py (the Open Food Facts feeder).

food_db_adapter.py is left unchanged. This module adds:

* add_model_predictions(product_data, restrictions)
    Attach a "model_predictions" block to any product dict the feeder returns
    (get_product_for_ai, or candidate["product"] from search_products_for_ai).

* get_model_predictions_tool(barcode, restrictions)
    A third AI tool, used after the AI has picked a candidate's barcode.
    Answers from the local table: no network call, under a second.

* MODEL_PREDICTIONS_TOOL
    Tool definition in the same style as SEARCH_FOOD_TOOL in README_FOOD_DB_ADAPTER.md.

Example
-------
    from food_db_adapter import search_products_for_ai
    from ml.feeder_bridge import add_model_predictions

    result = search_products_for_ai("Nutella 750 g jar", hydrate_limit=3)
    for cand in result["candidates"]:
        if cand.get("product"):
            add_model_predictions(cand["product"], ["vegan", "tree_nut"])
"""
from __future__ import annotations

from typing import Any

from .product_lookup import RESTRICTIONS, ProductLookup

_DB: ProductLookup | None = None


def _db() -> ProductLookup:
    """Load the prediction table once (~8 s), then reuse it."""
    global _DB
    if _DB is None:
        _DB = ProductLookup()
    return _DB


# Words the AI or the extension may use, mapped to the model's 12 restrictions.
RESTRICTION_SYNONYMS = {
    "vegan": "vegan", "vegetarian": "vegetarian", "pescetarian": "pescetarian", "pescatarian": "pescetarian",
    "dairy": "dairy", "milk": "dairy", "lactose": "dairy",
    "gluten": "gluten", "wheat": "gluten", "celiac": "gluten", "coeliac": "gluten",
    "soy": "soy", "soya": "soy",
    "egg": "egg", "eggs": "egg",
    "tree_nut": "tree_nut", "tree nut": "tree_nut", "tree nuts": "tree_nut", "nuts": "tree_nut",
    "peanut": "peanut", "peanuts": "peanut",
    "sesame": "sesame",
    "fish": "fish",
    "shellfish": "shellfish", "crustaceans": "shellfish", "molluscs": "shellfish",
}


def to_model_restrictions(words: list[str] | None) -> list[str]:
    """Map free-text restriction words (e.g. a restriction_profile's avoid_ingredients)
    to the model's restriction names. Unrecognised words are ignored."""
    out: list[str] = []
    for w in words or []:
        r = RESTRICTION_SYNONYMS.get(str(w).strip().lower())
        if r and r not in out:
            out.append(r)
    return out


def _alternatives(p: dict, wanted: list[str], n: int) -> list[dict]:
    """Swaps for a table product. If Open Food Facts gave it no categories, borrow the
    categories most of its closest products share (same as for store-page predictions)."""
    db = _db()
    if p["categories"]:
        return db.alternatives(p["code"], wanted, n=n)
    cats = inferred_categories(f'{p["product_name"] or ""} {p["brands"] or ""}', p["food_group"])
    if not cats and p["food_group"] == "unknown":
        return []
    return db.alternatives_for(dict(p, categories=cats), wanted, n=n)


def get_model_predictions_tool(barcode: Any, restrictions: list[str] | None = None,
                               alternatives: int = 3) -> dict[str, Any]:
    """Model answers for one barcode: food group, Yuka score, restriction flags,
    and healthier same-group alternatives that are safe for the restrictions."""
    db = _db()
    code = str(barcode).strip()
    p = db.lookup(code)
    if p is None:
        return {"status": "not_in_model_table", "barcode": code,
                "note": "Product is outside the 532,781 products the models cover; rely on the live feeder."}
    wanted = to_model_restrictions(restrictions)
    return {
        "status": "ok",
        "source": "Team 13 ML models (food group: neural net, Yuka score: neural net, diet/allergy: LightGBM)",
        "barcode": p["code"],
        "product_name": p["product_name"],
        "food_group": p["food_group"],
        "food_group_source": p["food_group_source"],
        "yuka_score": p["yuka_score"],
        "yuka_source": p["yuka_source"],
        "restriction_flags": {r: p["restrictions"][r] for r in (wanted or RESTRICTIONS)},
        "healthier_alternatives": [
            {"barcode": a["code"], "product_name": a["product_name"], "brand": a["brands"],
             "yuka_score": a["yuka_score"], "matched_on": a.get("matched_on"),
             "restriction_flags": {r: a["restrictions"][r] for r in wanted}}
            for a in _alternatives(p, wanted, alternatives)
        ],
        "how_to_read": ("'unknown' means the model was not confident enough: tell the user to check the label. "
                        "'model' sources are predictions, 'original' came with the data."),
    }


# Allergen tags on the live Open Food Facts record -> restrictions they make "not safe".
LABEL_TAG_RULES = {
    "en:milk": ["dairy", "vegan"],
    "en:gluten": ["gluten"],
    "en:soybeans": ["soy"],
    "en:eggs": ["egg", "vegan"],
    "en:nuts": ["tree_nut"],
    "en:peanuts": ["peanut"],
    "en:sesame-seeds": ["sesame"],
    "en:fish": ["fish", "vegan", "vegetarian"],
    "en:crustaceans": ["shellfish", "vegan", "vegetarian", "pescetarian"],
    "en:molluscs": ["shellfish", "vegan", "vegetarian", "pescetarian"],
}


DIETS = ("vegan", "vegetarian", "pescetarian")


def _label_not_safe(product_data: dict[str, Any]) -> dict[str, str]:
    """Restrictions the live label rules out, with the tag as evidence. Allergies follow "contains" and
    "may contain"; diets follow only what is in the product ("may contain milk" doesn't make it non-vegan)."""
    allergens = product_data.get("allergens") or {}
    declared = [str(t).lower() for t in allergens.get("declared_tags") or []]
    may = [str(t).lower() for t in allergens.get("may_contain_tags") or []]
    out: dict[str, str] = {}
    for tag in declared + may:
        for r in LABEL_TAG_RULES.get(tag, []):
            if r in DIETS and tag not in declared:
                continue
            out.setdefault(r, tag)
    return out


def _diet_rule_overrides(product_data: dict[str, Any], mp: dict[str, Any]) -> dict[str, Any]:
    """Apply the diet rules (product name, full ingredient list) on top of the model table's flags.
    Returns {target: {"model_said", "rule_said", "reason"}} for every flag changed."""
    from ml import live_rules as R
    name = product_data.get("product_name") or mp.get("product_name") or ""
    ing = (product_data.get("ingredients") or {}).get("text") or ""
    flags = mp["restriction_flags"]
    animal_in_list = bool(R.clean(ing).strip()) and (
        any(k in R.allergen_hits(R.clean(ing)) for k in ("dairy", "egg", "fish", "shellfish"))
        or R.RE_MEAT.search(R.clean(ing)) is not None)
    decided: dict[str, tuple[int, str]] = {}
    name_rules = R.name_diet_rules(name)
    for t, (v, why, strong) in name_rules.items():
        if strong:
            decided[t] = (v, why)
    for t, v in R.diet_from_ingredients(name, ing).items():
        decided.setdefault(t, (v, "no animal ingredient in the ingredient list"))
    if not animal_in_list:
        for t, (v, why, strong) in name_rules.items():
            decided.setdefault(t, (v, why))
    changed = {}
    for t, (v, why) in decided.items():
        val = "safe" if v else "not safe"
        if t in flags and flags[t] != val:
            changed[t] = {"model_said": flags[t], "rule_said": val, "reason": why}
            flags[t] = val
    return changed


def add_model_predictions(product_data: dict[str, Any], restrictions: list[str] | None = None) -> dict[str, Any]:
    """Attach model predictions to a feeder product dict, in place, and return it.

    The live label always wins over the model: if the Open Food Facts record declares
    an allergen (or "may contain" it), that restriction becomes "not safe" whatever the
    model said, and the override is listed in label_overrides."""
    barcode = product_data.get("barcode") or product_data.get("requested_barcode")
    mp = get_model_predictions_tool(barcode, restrictions)
    if mp.get("status") == "ok":
        mp["rule_overrides"] = _diet_rule_overrides(product_data, mp)
        overrides = {}
        for r, tag in _label_not_safe(product_data).items():
            if r in mp["restriction_flags"] and mp["restriction_flags"][r] != "not safe":
                overrides[r] = {"model_said": mp["restriction_flags"][r], "label_tag": tag}
                mp["restriction_flags"][r] = "not safe"
        mp["label_overrides"] = overrides
    product_data["model_predictions"] = mp
    return product_data


MODEL_PREDICTIONS_TOOL = {
    "name": "get_model_predictions",
    "description": (
        "Look up the team's trained models for a selected product barcode: food group, "
        "Yuka health score (0-100), safe / not safe / unknown flags for vegan, vegetarian, "
        "pescetarian, dairy, gluten, soy, egg, tree_nut, peanut, sesame, fish, shellfish, "
        "and up to 3 healthier products in the same food group that are safe for the user. "
        "Use it after search_food_products, especially when ingredient data is missing."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "barcode": {"type": "string", "description": "Barcode of the candidate the AI selected"},
            "restrictions": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "description": "User's restrictions, e.g. ['vegan', 'peanut']",
            },
        },
        "required": ["barcode"],
    },
}


# ---------------------------------------------------------------------------
# Products in no database: predict live from the store page (ml/live_model.py)
# ---------------------------------------------------------------------------
_LIVE = None
_STOP = {"and", "with", "the", "of", "in", "a", "an", "for", "to", "oz", "ct", "pk", "pack", "fl", "lb", "g", "ml",
         "count", "bag", "box", "jar", "bottle", "can", "cup", "size", "family", "value", "net", "wt"}


def _live():
    global _LIVE
    if _LIVE is None:
        from .live_model import LiveModels
        _LIVE = LiveModels()
    return _LIVE


def similar_products(name: str, group: str | None = None, k: int = 10) -> list[dict]:
    """Closest products in the model table by name words (rare words count more), same food group if known."""
    import math
    import re
    words = [w for w in re.findall(r"[a-z]+", (name or "").lower()) if len(w) > 2 and w not in _STOP]
    if not words:
        return []
    rows = [r for c, r in _db().products.items() if c == r["code"] and (not group or group == "unknown" or r["food_group"] == group)]
    texts = [f'{r["product_name"]} {r["brands"]}'.lower() for r in rows]
    df = {w: sum(w in t for t in texts) for w in words}
    idf = {w: math.log((len(rows) + 1) / (df[w] + 1)) for w in words}
    scored = [(sum(idf[w] for w in words if w in t), r) for t, r in zip(texts, rows)]
    scored = [x for x in scored if x[0] > 0]
    scored.sort(key=lambda x: -x[0])
    return [r for _, r in scored[:k]]


def inferred_categories(name: str, group: str | None) -> list[str]:
    """The category tags most of the closest products in the table share."""
    sim = [r for r in similar_products(name, group) if r["categories"]]
    counts: dict[str, int] = {}
    for r in sim:
        for t in r["categories"]:
            counts[t] = counts.get(t, 0) + 1
    if len(sim) > 1:
        return [t for t, c in counts.items() if c >= max(2, 0.4 * len(sim))]
    return list(sim[0]["categories"]) if sim else []


def live_predictions(page: dict, restrictions: list[str] | None = None, alternatives: int = 3) -> dict[str, Any]:
    """Model answers for a product found on a store page but in no database.
    page = ml.store_page.parse_store_page(...) output (name, brand, ingredients, warning, nutrients_100g)."""
    wanted = to_model_restrictions(restrictions)
    name = " ".join(x for x in (page.get("brand"), page.get("name")) if x)
    mp = _live().predict(name=name, ingredients=page.get("ingredients") or "", warning=page.get("warning") or "",
                         nutrients=page.get("nutrients_100g") or {}, restrictions=wanted or None)
    cats = inferred_categories(page.get("name") or name, mp["food_group"])
    pseudo = {"code": None, "food_group": mp["food_group"], "yuka_score": mp["yuka_score"] if mp["yuka_score"] is not None
              else mp["yuka_estimate_if_unsure"], "categories": cats}
    alts = _db().alternatives_for(pseudo, wanted, n=alternatives) if (cats or mp["food_group"] != "unknown") else []
    mp["inferred_categories"] = cats
    mp["live"] = True
    mp["healthier_alternatives"] = [
        {"barcode": a["code"], "product_name": a["product_name"], "brand": a["brands"], "yuka_score": a["yuka_score"],
         "matched_on": a.get("matched_on"), "restriction_flags": {r: a["restrictions"][r] for r in wanted}}
        for a in alts]
    return mp
