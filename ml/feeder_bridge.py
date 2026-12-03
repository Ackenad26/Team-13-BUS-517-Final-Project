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
    """Load the prediction table once (~3-5 s), then reuse it."""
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
             "yuka_score": a["yuka_score"]}
            for a in db.alternatives(p["code"], wanted, n=alternatives)
        ],
        "how_to_read": ("'unknown' means the model was not confident enough: tell the user to check the label. "
                        "'model' sources are predictions, 'original' came with the data."),
    }


def add_model_predictions(product_data: dict[str, Any], restrictions: list[str] | None = None) -> dict[str, Any]:
    """Attach model predictions to a feeder product dict, in place, and return it."""
    barcode = product_data.get("barcode") or product_data.get("requested_barcode")
    product_data["model_predictions"] = get_model_predictions_tool(barcode, restrictions)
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
