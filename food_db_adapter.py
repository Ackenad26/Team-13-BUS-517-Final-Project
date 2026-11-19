"""Open Food Facts adapter for the team's AI pipeline.

The recommended integration point for a user-entered product name is:

    candidate_set = search_products_for_ai(
        "Coca-Cola Soda - 12pk/12 fl oz Cans",
        search_hints={"brand": "Coca-Cola"},
    )

The website user never needs a barcode. The function returns ranked product
records and match evidence so the AI can make or explain the final selection.
Exact barcode lookup remains an internal hydration step after search.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import requests


API_URL = "https://world.openfoodfacts.org/api/v3.6/product/{barcode}.json"
SEARCH_URL = "https://search.openfoodfacts.org/search"
USER_AGENT = "UW-MSBA-FoodCompatibility/1.0 (BUS 517 class project)"
TIMEOUT_SECONDS = 20

# Asking only for needed fields reduces response size and makes the output
# contract easier for the AI team to understand.
PRODUCT_FIELDS = (
    "code,product_name,brands,quantity,product_quantity,product_quantity_unit,"
    "serving_size,serving_quantity,serving_quantity_unit,ingredients_text,ingredients_tags,"
    "ingredients_analysis_tags,allergens,allergens_tags,traces,traces_tags,"
    "nutriments,energy-kcal_100g,labels_tags,categories_tags,nutriscore_grade,nova_group,"
    "image_front_url"
)


class FoodDatabaseError(RuntimeError):
    """The food database could not provide a usable response."""


class ProductNotFoundError(FoodDatabaseError):
    """The barcode is valid, but Open Food Facts has no matching product."""


def _words(value: Any) -> set[str]:
    """Normalize text for reproducible local candidate ranking."""
    return set(_normalized_food_text(value).split())


def _normalized_food_text(value: Any) -> str:
    text = str(value or "").casefold()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"\b[a-z]{2}:", "", text)
    text = text.replace("-", " ").replace("_", " ")
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _contains_food_term(value: Any, term: str) -> bool:
    normalized_value = f" {_normalized_food_text(value)} "
    normalized_term = _normalized_food_text(term)
    return bool(normalized_term and f" {normalized_term} " in normalized_value)


def _product_evidence_fields(
    product_data: dict[str, Any]
) -> list[tuple[str, str, bool]]:
    """Return (field, value, is_trace_warning) tuples for exact matching."""
    ingredients = product_data.get("ingredients") or {}
    allergens = product_data.get("allergens") or {}
    fields: list[tuple[str, str, bool]] = []

    if ingredients.get("text"):
        fields.append(("ingredients.text", str(ingredients["text"]), False))
    fields.extend(
        ("ingredients.tags", str(value), False)
        for value in ingredients.get("tags") or []
    )
    if allergens.get("declared_text"):
        fields.append(
            ("allergens.declared_text", str(allergens["declared_text"]), False)
        )
    fields.extend(
        ("allergens.declared_tags", str(value), False)
        for value in allergens.get("declared_tags") or []
    )
    if allergens.get("may_contain_text"):
        fields.append(
            ("allergens.may_contain_text", str(allergens["may_contain_text"]), True)
        )
    fields.extend(
        ("allergens.may_contain_tags", str(value), True)
        for value in allergens.get("may_contain_tags") or []
    )
    fields.extend(
        ("categories", str(value), False)
        for value in product_data.get("categories") or []
    )
    if product_data.get("product_name"):
        fields.append(("product_name", str(product_data["product_name"]), False))
    return fields


def evaluate_product_restrictions(
    product_data: dict[str, Any], restriction_profile: dict[str, Any]
) -> dict[str, Any]:
    """Match only the exclusions explicitly supplied by the AI model.

    Example profile:
        {
            "avoid_ingredients": ["pork", "gelatin", "gelatine", "bacon"],
            "exclude_traces": True,
            "ingredient_aliases": {"pork": ["porcine"]}
        }

    The feeder does not decide which terms belong in the profile.
    """
    restrictions = restriction_profile.get("avoid_ingredients") or []
    if isinstance(restrictions, str):
        restrictions = [restrictions]
    restrictions = [
        _normalized_food_text(value) for value in restrictions if str(value).strip()
    ]

    raw_aliases = restriction_profile.get("ingredient_aliases") or {}
    if not isinstance(raw_aliases, dict):
        raise ValueError("ingredient_aliases must be a dictionary")
    custom_aliases = {
        _normalized_food_text(key): value
        for key, value in raw_aliases.items()
        if _normalized_food_text(key)
    }
    exclude_traces = bool(restriction_profile.get("exclude_traces", True))
    evidence_fields = _product_evidence_fields(product_data)
    ingredient_data_available = bool(
        (product_data.get("ingredients") or {}).get("text")
        or (product_data.get("ingredients") or {}).get("tags")
        or (product_data.get("allergens") or {}).get("declared_tags")
        or (product_data.get("allergens") or {}).get("may_contain_tags")
    )

    matches: list[dict[str, Any]] = []
    uncertain: list[dict[str, Any]] = []
    reasons: list[str] = []

    for restriction in restrictions:
        terms = {restriction}
        alias_values = custom_aliases.get(restriction) or []
        if isinstance(alias_values, str):
            alias_values = [alias_values]
        terms.update(
            _normalized_food_text(value)
            for value in alias_values
            if str(value).strip()
        )

        restriction_matches = []
        for field_name, value, is_trace in evidence_fields:
            matched_term = next(
                (
                    term
                    for term in sorted(terms, key=len, reverse=True)
                    if _contains_food_term(value, term)
                ),
                None,
            )
            if not matched_term or (is_trace and not exclude_traces):
                continue
            restriction_matches.append(
                {
                    "restriction": restriction,
                    "matched_term": matched_term,
                    "field": field_name,
                    "evidence": value,
                    "match_type": "trace" if is_trace else "contains",
                }
            )

        if restriction_matches:
            matches.extend(restriction_matches)
            match_kind = "trace warning for" if restriction_matches[0]["match_type"] == "trace" else "contains"
            reasons.append(f"Product {match_kind} excluded ingredient: {restriction}")
        elif not ingredient_data_available:
            uncertain.append(
                {
                    "restriction": restriction,
                    "reason": "Ingredient and allergen data are missing",
                }
            )

    if not restrictions:
        return {
            "can_eat": None,
            "status": "not_checked",
            "checked_restrictions": [],
            "matches": [],
            "uncertain": [],
            "reasons": [],
            "warnings": ["The AI model supplied no ingredient exclusions"],
        }
    if matches:
        status = "incompatible"
        can_eat: bool | None = False
    elif uncertain:
        status = "uncertain"
        can_eat = None
        reasons.append("The database lacks enough data to verify every exclusion")
    else:
        status = "compatible"
        can_eat = True

    return {
        "can_eat": can_eat,
        "status": status,
        "checked_restrictions": restrictions,
        "matches": matches,
        "uncertain": uncertain,
        "reasons": reasons,
        "warnings": [
            "Open Food Facts records may be incomplete; verify the package label"
        ],
    }


def _brand_text(value: Any) -> str | None:
    if isinstance(value, list):
        return ", ".join(str(item) for item in value if item) or None
    return str(value).strip() if value else None


SIZE_RE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(fl\s*oz|ml|cl|dl|liters?|litres?|l|kg|grams?|g|lbs?|oz)\b",
    re.IGNORECASE,
)

CONTAINER_NAMES = {
    "can": "can",
    "cans": "can",
    "bottle": "bottle",
    "bottles": "bottle",
    "box": "box",
    "boxes": "box",
    "carton": "carton",
    "cartons": "carton",
    "bag": "bag",
    "bags": "bag",
    "pouch": "pouch",
    "pouches": "pouch",
    "jar": "jar",
    "jars": "jar",
    "tub": "tub",
    "tubs": "tub",
}


def _extract_pack_count(value: Any) -> int | None:
    text = str(value or "").casefold()
    patterns = (
        r"\bpack\s+of\s+(\d+)\b",
        r"\b(\d+)\s*(?:-\s*)?(?:pk|pack|ct|count)\b",
        r"\b(\d+)\s*[x×]\s*(?=\d)",
        r"\b(\d+)\s+(?:cans?|bottles?|boxes?|cartons?|bags?|pouches?|jars?|tubs?)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return None


def _extract_container_type(value: Any) -> str | None:
    words = re.findall(r"[a-z]+", str(value or "").casefold())
    return next((CONTAINER_NAMES[word] for word in words if word in CONTAINER_NAMES), None)


def _extract_size_text(value: Any) -> str | None:
    match = SIZE_RE.search(str(value or ""))
    if not match:
        return None
    amount = match.group(1).replace(",", ".")
    unit = re.sub(r"\s+", " ", match.group(2).casefold()).strip()
    unit = {"fluid ounce": "fl oz", "fluid ounces": "fl oz"}.get(unit, unit)
    return f"{amount} {unit}"


def parse_product_query(product_query: str) -> dict[str, Any]:
    """Split a retail-style description into name and package attributes."""
    original = str(product_query or "").strip()
    if not original:
        raise ValueError("product_query is required")

    pack_count = _extract_pack_count(original)
    unit_size = _extract_size_text(original)
    container_type = _extract_container_type(original)

    cleaned = original
    cleanup_patterns = (
        r"\bpack\s+of\s+\d+\b",
        r"\b\d+\s*(?:-\s*)?(?:pk|pack|ct|count)\b",
        r"\b\d+\s*[x×]\s*(?=\d)",
    )
    for pattern in cleanup_patterns:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
    cleaned = SIZE_RE.sub(" ", cleaned)
    cleaned = re.sub(
        r"\b(?:cans?|bottles?|boxes?|cartons?|bags?|pouches?|jars?|tubs?)\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+(?:-|–|—)\s+|[/|]", " ", cleaned)
    cleaned = re.sub(r"[()[\],]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -_/,")
    if not cleaned:
        raise ValueError("Could not extract a product name from product_query")

    total_quantity = None
    total_quantity_unit = None
    normalized = _normalized_size(unit_size)
    if normalized:
        multiplier = pack_count or 1
        total_quantity = round(normalized[1] * multiplier, 3)
        total_quantity_unit = "ml" if normalized[0] == "volume_ml" else "g"

    return {
        "original_query": original,
        "product_name": cleaned,
        "package": {
            "pack_count": pack_count,
            "unit_size": unit_size,
            "container_type": container_type,
            "calculated_total_quantity": total_quantity,
            "calculated_total_quantity_unit": total_quantity_unit,
        },
    }


def _normalized_size(value: Any) -> tuple[str, float] | None:
    """Convert common package sizes to ml or g for approximate comparison."""
    text = str(value or "").casefold().replace(",", ".")
    text = text.replace("fluid ounces", "fl oz").replace("fluid ounce", "fl oz")
    text = re.sub(r"\s+", " ", text)
    match = SIZE_RE.search(text)
    if not match:
        return None

    amount = float(match.group(1))
    unit = re.sub(r"\s+", "", match.group(2))
    conversions = {
        "ml": ("volume_ml", 1.0),
        "cl": ("volume_ml", 10.0),
        "dl": ("volume_ml", 100.0),
        "l": ("volume_ml", 1000.0),
        "liter": ("volume_ml", 1000.0),
        "liters": ("volume_ml", 1000.0),
        "litre": ("volume_ml", 1000.0),
        "litres": ("volume_ml", 1000.0),
        "floz": ("volume_ml", 29.5735),
        "g": ("weight_g", 1.0),
        "gram": ("weight_g", 1.0),
        "grams": ("weight_g", 1.0),
        "kg": ("weight_g", 1000.0),
        "oz": ("weight_g", 28.3495),
        "lb": ("weight_g", 453.592),
        "lbs": ("weight_g", 453.592),
    }
    dimension, factor = conversions[unit]
    return dimension, amount * factor


def _size_match_score(requested_size: Any, candidate_size: Any) -> float:
    requested = _normalized_size(requested_size)
    candidate = _normalized_size(candidate_size)
    if not requested or not candidate or requested[0] != candidate[0]:
        return 0.0
    difference = abs(requested[1] - candidate[1])
    tolerance = max(requested[1], candidate[1]) * 0.03
    return 1.0 if difference <= tolerance else 0.0


NON_IDENTIFYING_NAME_WORDS = {"beverage", "drink", "soda", "soft"}


def _name_match_evidence(requested_name: Any, candidate_name: Any) -> dict[str, Any]:
    """Return balanced name-match evidence for the AI and local ranking."""
    requested_words = _words(requested_name) - NON_IDENTIFYING_NAME_WORDS
    candidate_words = _words(candidate_name) - NON_IDENTIFYING_NAME_WORDS
    if not requested_words or not candidate_words:
        return {
            "requested_term_coverage": 0.0,
            "candidate_term_precision": 0.0,
            "f1_similarity": 0.0,
            "exact_normalized_name": False,
            "name_score": 0.0,
        }

    overlap = len(requested_words & candidate_words)
    coverage = overlap / len(requested_words)
    precision = overlap / len(candidate_words)
    f1 = 0.0 if not overlap else 2 * coverage * precision / (coverage + precision)
    exact = requested_words == candidate_words
    return {
        "requested_term_coverage": round(coverage, 3),
        "candidate_term_precision": round(precision, 3),
        "f1_similarity": round(f1, 3),
        "exact_normalized_name": exact,
        "name_score": round(0.75 * f1 + 0.25 * float(exact), 3),
    }


def _match_score(
    requested_name: str,
    requested_brand: str | None,
    requested_size: str | None,
    requested_pack_count: int | None,
    requested_container_type: str | None,
    candidate: dict[str, Any],
) -> float:
    name_evidence = _name_match_evidence(
        requested_name, candidate.get("product_name")
    )
    name_score = name_evidence["name_score"]
    if not name_score:
        return 0.0
    requested_brand_words = _words(requested_brand)
    candidate_brand_words = _words(_brand_text(candidate.get("brands")))
    brand_score = (
        len(requested_brand_words & candidate_brand_words) / len(requested_brand_words)
        if requested_brand_words
        else 0.0
    )
    candidate_text = " ".join(
        str(value or "")
        for value in (
            candidate.get("product_name"),
            candidate.get("quantity"),
            candidate.get("serving_size"),
        )
    )
    size_score = _size_match_score(requested_size, candidate.get("quantity"))
    candidate_pack_count = _extract_pack_count(candidate_text)
    candidate_container = _extract_container_type(candidate_text)
    pack_score = float(
        requested_pack_count is not None and candidate_pack_count == requested_pack_count
    )
    container_score = float(
        requested_container_type is not None
        and candidate_container == requested_container_type
    )

    weighted_parts = [(name_score, 0.6)]
    if requested_brand:
        weighted_parts.append((brand_score, 0.2))
    if requested_size:
        weighted_parts.append((size_score, 0.12))
    if requested_pack_count is not None:
        weighted_parts.append((pack_score, 0.06))
    if requested_container_type:
        weighted_parts.append((container_score, 0.02))

    total_weight = sum(weight for _, weight in weighted_parts)
    return round(
        sum(score * weight for score, weight in weighted_parts) / total_weight,
        3,
    )


def _candidate_match_evidence(
    requested_name: str,
    requested_brand: str | None,
    requested_size: str | None,
    requested_pack_count: int | None,
    requested_container_type: str | None,
    hit: dict[str, Any],
) -> dict[str, Any]:
    """Explain candidate agreement without making the AI's final decision."""
    candidate_text = " ".join(
        str(value or "")
        for value in (
            hit.get("product_name"),
            hit.get("quantity"),
            hit.get("serving_size"),
        )
    )
    candidate_brand = _brand_text(hit.get("brands"))
    candidate_pack_count = _extract_pack_count(candidate_text)
    candidate_container = _extract_container_type(candidate_text)
    brand_match = (
        None
        if not requested_brand or not candidate_brand
        else bool(_words(requested_brand) & _words(candidate_brand))
    )
    size_match = (
        None
        if not requested_size or not hit.get("quantity")
        else bool(_size_match_score(requested_size, hit.get("quantity")))
    )
    pack_match = (
        None
        if requested_pack_count is None or candidate_pack_count is None
        else requested_pack_count == candidate_pack_count
    )
    container_match = (
        None
        if not requested_container_type or not candidate_container
        else requested_container_type == candidate_container
    )
    return {
        "name": _name_match_evidence(requested_name, hit.get("product_name")),
        "brand_match": brand_match,
        "size_match": size_match,
        "pack_count_match": pack_match,
        "container_type_match": container_match,
    }


def _candidate_confidence(
    score: float, evidence: dict[str, Any], requested_fields: list[str]
) -> str:
    checks = [evidence[field] for field in requested_fields]
    if any(value is False for value in checks):
        return "low"
    if score >= 0.85 and not any(value is None for value in checks):
        return "high"
    if score >= 0.60:
        return "medium"
    return "low"


def normalize_barcode(barcode: Any) -> str:
    """Return a clean 8, 12, 13, or 14-digit barcode.

    This accepts display strings such as ``"737628064502 (UPC-A)"`` while
    rejecting ambiguous or incorrectly sized input.
    """
    text = str(barcode or "").strip()
    standalone = re.search(r"(?<!\d)(\d{8}|\d{12,14})(?!\d)", text)
    digits = standalone.group(1) if standalone else re.sub(r"\D", "", text)

    if len(digits) not in {8, 12, 13, 14}:
        raise ValueError("Barcode must contain 8, 12, 13, or 14 digits")
    return digits


def _nutrition_per_100g(product: dict[str, Any]) -> dict[str, Any]:
    """Select the nutrition values most useful to the AI and UI."""
    # v3 returns nutrition in a structured nutrient map. Keeping a small v2
    # fallback makes the adapter tolerant if the team later changes endpoints.
    nutrient_map = (
        (product.get("nutrition") or {})
        .get("aggregated_set", {})
        .get("nutrients", {})
    )
    nutriments = product.get("nutriments") or {}

    def value(v3_name: str, v2_name: str) -> Any:
        nutrient = nutrient_map.get(v3_name) or {}
        return nutrient.get("value", nutriments.get(v2_name))

    return {
        "calories_kcal": value("energy-kcal", "energy-kcal_100g"),
        "fat_g": value("fat", "fat_100g"),
        "saturated_fat_g": value("saturated-fat", "saturated-fat_100g"),
        "carbohydrates_g": value("carbohydrates", "carbohydrates_100g"),
        "sugars_g": value("sugars", "sugars_100g"),
        "fiber_g": value("fiber", "fiber_100g"),
        "protein_g": value("proteins", "proteins_100g"),
        "salt_g": value("salt", "salt_100g"),
        "sodium_g": value("sodium", "sodium_100g"),
    }


def _format_for_ai(product: dict[str, Any], requested_barcode: str) -> dict[str, Any]:
    """Convert the Open Food Facts record into the team's stable contract."""
    package_text = product.get("quantity")
    container_text = " ".join(
        str(value or "")
        for value in (
            product.get("product_name"),
            package_text,
            product.get("serving_size"),
        )
    )
    return {
        "source": "Open Food Facts",
        "requested_barcode": requested_barcode,
        "barcode": product.get("code") or requested_barcode,
        "product_name": product.get("product_name"),
        "brand": product.get("brands"),
        "package": {
            "display_size": product.get("quantity"),
            "pack_count": _extract_pack_count(package_text),
            "unit_size": _extract_size_text(package_text),
            "container_type": _extract_container_type(container_text),
            "total_quantity": product.get("product_quantity"),
            "quantity_unit": product.get("product_quantity_unit"),
            "serving_size": product.get("serving_size"),
            "serving_quantity": product.get("serving_quantity"),
            "serving_quantity_unit": product.get("serving_quantity_unit"),
        },
        "ingredients": {
            "text": product.get("ingredients_text"),
            "tags": product.get("ingredients_tags") or [],
            "analysis_tags": product.get("ingredients_analysis_tags") or [],
        },
        "allergens": {
            "declared_text": product.get("allergens"),
            "declared_tags": product.get("allergens_tags") or [],
            "may_contain_text": product.get("traces"),
            "may_contain_tags": product.get("traces_tags") or [],
        },
        "nutrition_per_100g": _nutrition_per_100g(product),
        "labels": product.get("labels_tags") or [],
        "categories": product.get("categories_tags") or [],
        "scores": {
            "nutriscore_grade": product.get("nutriscore_grade"),
            "nova_group": product.get("nova_group"),
        },
        "image_url": product.get("image_front_url"),
    }


def get_product_for_ai(
    barcode: Any, restriction_profile: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Fetch one product and return a JSON-friendly AI input dictionary.

    Raises:
        ValueError: The supplied barcode is not a supported length.
        ProductNotFoundError: Open Food Facts has no record for the barcode.
        FoodDatabaseError: The request failed or returned malformed data.
    """
    clean_barcode = normalize_barcode(barcode)

    try:
        response = requests.get(
            API_URL.format(barcode=clean_barcode),
            params={"fields": PRODUCT_FIELDS},
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise FoodDatabaseError(f"Could not reach Open Food Facts: {exc}") from exc

    if response.status_code == 404:
        raise ProductNotFoundError(
            f"No Open Food Facts product found for barcode {clean_barcode}"
        )

    try:
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise FoodDatabaseError(f"Open Food Facts returned HTTP {response.status_code}") from exc
    except ValueError as exc:
        raise FoodDatabaseError("Open Food Facts returned invalid JSON") from exc

    product = payload.get("product")
    if not isinstance(product, dict) or not product:
        raise ProductNotFoundError(
            f"No Open Food Facts product found for barcode {clean_barcode}"
        )

    product_data = _format_for_ai(product, clean_barcode)
    if restriction_profile is not None:
        product_data["restriction_check"] = evaluate_product_restrictions(
            product_data, restriction_profile
        )
    return product_data


def search_product_candidates(
    item_name: str,
    brand: str | None = None,
    package_size: str | None = None,
    pack_count: int | None = None,
    container_type: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Return ranked Open Food Facts candidates for a webpage product name.

    These are intentionally lightweight search results. The selected result is
    fetched again by barcode before its facts are sent to the AI.
    """
    item_name = str(item_name or "").strip()
    brand = str(brand or "").strip() or None
    package_size = str(package_size or "").strip() or None
    container_type = str(container_type or "").casefold().strip() or None
    if pack_count is not None and (not isinstance(pack_count, int) or pack_count < 1):
        raise ValueError("pack_count must be a positive integer")
    if not item_name:
        raise ValueError("item_name is required")
    if not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")

    search_name = re.sub(
        r"\b(?:soft\s+drink|soda|beverage)\b",
        " ",
        item_name,
        flags=re.IGNORECASE,
    )
    search_name = re.sub(r"\s+", " ", search_name).strip() or item_name
    name_words = _words(search_name)
    brand_words = _words(brand)
    query = search_name if brand_words <= name_words else f"{search_name} {brand}"
    try:
        response = requests.get(
            SEARCH_URL,
            params={
                "q": query,
                "page_size": min(max(limit * 10, 30), 100),
                "boost_phrase": "true",
                "fields": "code,product_name,brands,quantity,serving_size",
            },
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        raise FoodDatabaseError(f"Product name search failed: {exc}") from exc
    except ValueError as exc:
        raise FoodDatabaseError("Product search returned invalid JSON") from exc

    candidates: list[dict[str, Any]] = []
    seen_barcodes: set[str] = set()
    requested_evidence_fields = []
    if brand:
        requested_evidence_fields.append("brand_match")
    if package_size:
        requested_evidence_fields.append("size_match")
    if pack_count is not None:
        requested_evidence_fields.append("pack_count_match")
    if container_type:
        requested_evidence_fields.append("container_type_match")
    for hit in payload.get("hits") or []:
        try:
            barcode = normalize_barcode(hit.get("code"))
        except ValueError:
            continue
        if barcode in seen_barcodes:
            continue
        seen_barcodes.add(barcode)
        candidate_text = " ".join(
            str(value or "")
            for value in (
                hit.get("product_name"),
                hit.get("quantity"),
                hit.get("serving_size"),
            )
        )
        score = _match_score(
            item_name,
            brand,
            package_size,
            pack_count,
            container_type,
            hit,
        )
        match_evidence = _candidate_match_evidence(
            item_name,
            brand,
            package_size,
            pack_count,
            container_type,
            hit,
        )
        candidates.append(
            {
                "barcode": barcode,
                "product_name": hit.get("product_name"),
                "brand": _brand_text(hit.get("brands")),
                "package_size": hit.get("quantity"),
                "serving_size": hit.get("serving_size"),
                "pack_count": _extract_pack_count(candidate_text),
                "container_type": _extract_container_type(candidate_text),
                "match_score": score,
                "confidence": _candidate_confidence(
                    score, match_evidence, requested_evidence_fields
                ),
                "match_evidence": match_evidence,
            }
        )

    candidates.sort(key=lambda candidate: candidate["match_score"], reverse=True)
    for rank, candidate in enumerate(candidates[:limit], start=1):
        candidate["rank"] = rank
    return candidates[:limit]


def search_products_for_ai(
    product_query: str,
    search_hints: dict[str, Any] | None = None,
    restriction_profile: dict[str, Any] | None = None,
    limit: int = 5,
    hydrate_limit: int = 3,
) -> dict[str, Any]:
    """Return grounded candidates so the AI can make the final identification.

    The website user supplies only ``product_query``. An AI may optionally add
    structured hints such as product_name, brand, package_size, pack_count, and
    container_type. The feeder ranks and retrieves records but does not claim
    that the first candidate is definitively the user's product.
    """
    if search_hints is None:
        search_hints = {}
    if not isinstance(search_hints, dict):
        raise ValueError("search_hints must be a dictionary")
    if not 1 <= limit <= 10:
        raise ValueError("limit must be between 1 and 10")
    if not 0 <= hydrate_limit <= limit:
        raise ValueError("hydrate_limit must be between 0 and limit")

    parsed = parse_product_query(product_query)
    parsed_package = parsed["package"]
    product_name = str(
        search_hints.get("product_name") or parsed["product_name"]
    ).strip()
    brand = str(search_hints.get("brand") or "").strip() or None
    package_size = str(
        search_hints.get("package_size") or parsed_package.get("unit_size") or ""
    ).strip() or None
    pack_count = search_hints.get("pack_count", parsed_package.get("pack_count"))
    container_type = str(
        search_hints.get("container_type")
        or parsed_package.get("container_type")
        or ""
    ).casefold().strip() or None

    candidates = search_product_candidates(
        item_name=product_name,
        brand=brand,
        package_size=package_size,
        pack_count=pack_count,
        container_type=container_type,
        limit=limit,
    )
    if not candidates:
        return {
            "status": "no_candidates",
            "user_query": product_query,
            "parsed_query": parsed,
            "ai_search_hints": search_hints,
            "candidate_count": 0,
            "candidates": [],
            "ai_instruction": "Ask the user for a brand, size, or more exact name.",
        }

    requested_evidence_fields = []
    if brand:
        requested_evidence_fields.append("brand_match")
    if package_size:
        requested_evidence_fields.append("size_match")
    if pack_count is not None:
        requested_evidence_fields.append("pack_count_match")
    if container_type:
        requested_evidence_fields.append("container_type_match")
    hydrated = []
    for candidate in candidates:
        item = dict(candidate)
        if candidate["rank"] <= hydrate_limit:
            try:
                item["product"] = get_product_for_ai(
                    candidate["barcode"],
                    restriction_profile=restriction_profile,
                )
                item["retrieval_status"] = "retrieved"
                product = item["product"]
                product_package = product.get("package") or {}
                full_record = {
                    "product_name": product.get("product_name"),
                    "brands": product.get("brand"),
                    "quantity": product_package.get("display_size"),
                    "serving_size": product_package.get("serving_size"),
                }
                item["match_evidence"] = _candidate_match_evidence(
                    product_name,
                    brand,
                    package_size,
                    pack_count,
                    container_type,
                    full_record,
                )
                item["confidence"] = _candidate_confidence(
                    item["match_score"],
                    item["match_evidence"],
                    requested_evidence_fields,
                )
            except FoodDatabaseError as exc:
                item["product"] = None
                item["retrieval_status"] = "unavailable"
                item["retrieval_error"] = str(exc)
        else:
            item["product"] = None
            item["retrieval_status"] = "search_metadata_only"
        hydrated.append(item)

    top_score = hydrated[0]["match_score"]
    runner_up_score = hydrated[1]["match_score"] if len(hydrated) > 1 else None
    score_margin = (
        round(top_score - runner_up_score, 3)
        if runner_up_score is not None
        else None
    )
    close_candidates = bool(score_margin is not None and score_margin < 0.08)
    if hydrated[0]["confidence"] == "low":
        status = "low_confidence"
        ai_instruction = "Do not assume a match; ask for a brand, size, or clearer name."
    elif close_candidates:
        status = "ambiguous"
        ai_instruction = "Compare candidate evidence or ask the user to clarify."
    else:
        status = "candidate_set"
        ai_instruction = "Select only if the evidence supports the user's product."

    return {
        "status": status,
        "user_query": product_query,
        "parsed_query": parsed,
        "ai_search_hints": search_hints,
        "resolved_search": {
            "product_name": product_name,
            "brand": brand,
            "package_size": package_size,
            "pack_count": pack_count,
            "container_type": container_type,
        },
        "candidate_count": len(hydrated),
        "top_score_margin": score_margin,
        "candidates": hydrated,
        "ai_instruction": ai_instruction,
        "warnings": [
            "Name search is not proof of product identity.",
            "The AI must disclose ambiguity and must not invent missing facts.",
        ],
    }


def get_product_by_name_for_ai(
    item_name: str,
    brand: str | None = None,
    package_size: str | None = None,
    pack_count: int | None = None,
    container_type: str | None = None,
    restriction_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Find a named product, hydrate the best match, and return AI-ready data.

    Name search is inherently less exact than a barcode lookup. Search metadata
    and alternative candidates are included so downstream code can disclose or
    resolve ambiguity instead of presenting the match as certain.
    """
    candidates = search_product_candidates(
        item_name,
        brand,
        package_size=package_size,
        pack_count=pack_count,
        container_type=container_type,
        limit=5,
    )
    if not candidates:
        raise ProductNotFoundError(
            f"No Open Food Facts matches found for {item_name!r}"
        )

    selected: dict[str, Any] | None = None
    product_data: dict[str, Any] | None = None
    for candidate in candidates:
        try:
            product_data = get_product_for_ai(candidate["barcode"])
            selected = candidate
            break
        except ProductNotFoundError:
            continue

    if product_data is None or selected is None:
        raise ProductNotFoundError(
            f"Search found candidates for {item_name!r}, but none could be retrieved"
        )

    alternatives = [
        candidate
        for candidate in candidates
        if candidate["barcode"] != selected["barcode"]
    ]
    score_margin = (
        round(selected["match_score"] - alternatives[0]["match_score"], 3)
        if alternatives
        else None
    )
    ambiguous = bool(score_margin is not None and score_margin < 0.08)
    database_package = product_data["package"]
    package_match = {
        "size": None
        if not package_size
        or not (database_package.get("unit_size") or database_package.get("display_size"))
        else bool(
            _size_match_score(
                package_size,
                database_package.get("unit_size") or database_package.get("display_size"),
            )
        ),
        "pack_count": None
        if pack_count is None or database_package.get("pack_count") is None
        else pack_count == database_package["pack_count"],
        "container_type": None
        if not container_type or not database_package.get("container_type")
        else container_type == database_package["container_type"],
    }
    requested_checks = []
    if package_size:
        requested_checks.append(package_match["size"])
    if pack_count is not None:
        requested_checks.append(package_match["pack_count"])
    if container_type:
        requested_checks.append(package_match["container_type"])
    package_mismatch = any(value is False for value in requested_checks)
    package_unverified = any(value is None for value in requested_checks)
    product_data["search_match"] = {
        "query_name": item_name,
        "query_brand": brand,
        "query_package_size": package_size,
        "query_pack_count": pack_count,
        "query_container_type": container_type,
        "match_score": selected["match_score"],
        "confidence": selected.get("confidence"),
        "score_margin": score_margin,
        "ai_selection_required": True,
        "selection_status": (
            "package_mismatch"
            if package_mismatch
            else "low_confidence"
            if selected.get("confidence") == "low"
            else "package_unverified"
            if package_unverified
            else "ambiguous"
            if ambiguous
            else "best_match"
        ),
        "package_match": package_match,
        "alternatives": alternatives,
    }
    if restriction_profile is not None:
        product_data["restriction_check"] = evaluate_product_restrictions(
            product_data, restriction_profile
        )
    return product_data


def get_product_by_query_for_ai(
    product_query: str,
    brand: str | None = None,
    restriction_profile: dict[str, Any] | None = None,
    alternative_limit: int = 0,
    alternative_goal: dict[str, Any] | None = None,
    alternative_search_hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse one retail-style product string and return the best grounded match.

    Example input: ``Coca-Cola Soda - 12pk/12 fl oz Cans``.
    """
    parsed = parse_product_query(product_query)
    requested_package = parsed["package"]
    product_data = get_product_by_name_for_ai(
        item_name=parsed["product_name"],
        brand=brand,
        package_size=requested_package["unit_size"],
        pack_count=requested_package["pack_count"],
        container_type=requested_package["container_type"],
        restriction_profile=restriction_profile,
    )
    parsed["brand"] = brand
    product_data["requested_product"] = parsed
    if alternative_limit:
        try:
            product_data["alternative_candidates"] = find_alternative_candidates(
                product_data,
                restriction_profile=restriction_profile,
                limit=alternative_limit,
                alternative_goal=alternative_goal,
                alternative_search_hints=alternative_search_hints,
            )
        except FoodDatabaseError as exc:
            product_data["alternative_candidates"] = {
                "status": "unavailable",
                "reason": str(exc),
                "compatible_candidates": [],
                "unverified_candidates": [],
            }
    return product_data


NUTRISCORE_RANK = {"a": 5, "b": 4, "c": 3, "d": 2, "e": 1}

NUTRIENT_ALIASES = {
    "calories": "calories_kcal",
    "calories_kcal": "calories_kcal",
    "fat": "fat_g",
    "fat_g": "fat_g",
    "saturated_fat": "saturated_fat_g",
    "saturated_fat_g": "saturated_fat_g",
    "carbohydrates": "carbohydrates_g",
    "carbohydrates_g": "carbohydrates_g",
    "sugar": "sugars_g",
    "sugars": "sugars_g",
    "sugars_g": "sugars_g",
    "fiber": "fiber_g",
    "fibre": "fiber_g",
    "fiber_g": "fiber_g",
    "protein": "protein_g",
    "protein_g": "protein_g",
    "salt": "salt_g",
    "salt_g": "salt_g",
    "sodium": "sodium_g",
    "sodium_g": "sodium_g",
}


def _normalize_alternative_goal(
    alternative_goal: dict[str, Any] | None,
) -> dict[str, str] | None:
    """Validate a nutrient preference supplied by the AI model."""
    if alternative_goal is None:
        return None
    if not isinstance(alternative_goal, dict):
        raise ValueError("alternative_goal must be a dictionary")

    raw_nutrient = _normalized_food_text(alternative_goal.get("nutrient")).replace(
        " ", "_"
    )
    nutrient = NUTRIENT_ALIASES.get(raw_nutrient)
    if nutrient is None:
        allowed = ", ".join(sorted(NUTRIENT_ALIASES))
        raise ValueError(f"Unsupported alternative nutrient. Use one of: {allowed}")

    direction = str(alternative_goal.get("direction") or "").casefold().strip()
    direction_aliases = {
        "more": "more",
        "higher": "more",
        "increase": "more",
        "less": "less",
        "lower": "less",
        "decrease": "less",
    }
    if direction not in direction_aliases:
        raise ValueError("alternative goal direction must be 'more' or 'less'")
    return {"nutrient": nutrient, "direction": direction_aliases[direction]}


def _preference_comparison(
    original: dict[str, Any],
    candidate: dict[str, Any],
    goal: dict[str, str] | None,
) -> dict[str, Any] | None:
    """Compare a requested nutrient using Open Food Facts values per 100 g."""
    if goal is None:
        return None
    nutrient = goal["nutrient"]
    original_value = (original.get("nutrition_per_100g") or {}).get(nutrient)
    candidate_value = (candidate.get("nutrition_per_100g") or {}).get(nutrient)
    if not isinstance(original_value, (int, float)) or not isinstance(
        candidate_value, (int, float)
    ):
        status = "unknown"
        difference = None
        percent_change = None
    else:
        difference = round(candidate_value - original_value, 3)
        meets = difference > 0 if goal["direction"] == "more" else difference < 0
        status = "meets_goal" if meets else "does_not_meet_goal"
        percent_change = (
            round((difference / original_value) * 100, 1)
            if original_value != 0
            else None
        )
    return {
        "nutrient": nutrient,
        "direction": goal["direction"],
        "basis": "per_100g",
        "original_value": original_value,
        "candidate_value": candidate_value,
        "difference": difference,
        "percent_change": percent_change,
        "status": status,
    }


def _health_comparison(
    original: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    original_scores = original.get("scores") or {}
    candidate_scores = candidate.get("scores") or {}
    original_grade = str(original_scores.get("nutriscore_grade") or "").casefold()
    candidate_grade = str(candidate_scores.get("nutriscore_grade") or "").casefold()
    original_rank = NUTRISCORE_RANK.get(original_grade)
    candidate_rank = NUTRISCORE_RANK.get(candidate_grade)

    if original_rank is None or candidate_rank is None:
        nutrition_change = "unknown"
    elif candidate_rank > original_rank:
        nutrition_change = "better"
    elif candidate_rank < original_rank:
        nutrition_change = "worse"
    else:
        nutrition_change = "same"

    original_nova = original_scores.get("nova_group")
    candidate_nova = candidate_scores.get("nova_group")
    if not isinstance(original_nova, (int, float)) or not isinstance(
        candidate_nova, (int, float)
    ):
        processing_change = "unknown"
    elif candidate_nova < original_nova:
        processing_change = "less_processed"
    elif candidate_nova > original_nova:
        processing_change = "more_processed"
    else:
        processing_change = "same"

    return {
        "original_nutriscore": original_scores.get("nutriscore_grade"),
        "candidate_nutriscore": candidate_scores.get("nutriscore_grade"),
        "nutrition_change": nutrition_change,
        "original_nova_group": original_nova,
        "candidate_nova_group": candidate_nova,
        "processing_change": processing_change,
    }


def _alternative_sort_key(hit: dict[str, Any]) -> tuple[int, int]:
    grade_rank = NUTRISCORE_RANK.get(
        str(hit.get("nutriscore_grade") or "").casefold(), 0
    )
    nova = hit.get("nova_group")
    nova_rank = int(nova) if isinstance(nova, (int, float)) else 99
    return (-grade_rank, nova_rank)


def _string_list(value: Any, field_name: str) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a string or list of strings")
    return [str(item).strip() for item in value if str(item).strip()]


def _normalize_alternative_search_hints(
    hints: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate semantic search constraints supplied by the AI model."""
    if hints is None:
        return None
    if not isinstance(hints, dict):
        raise ValueError("alternative_search_hints must be a dictionary")

    product_type = str(hints.get("product_type") or "").strip() or None
    include_terms = _string_list(hints.get("include_terms"), "include_terms")
    exclude_terms = _string_list(hints.get("exclude_terms"), "exclude_terms")
    category_tags = _string_list(hints.get("category_tags"), "category_tags")
    if product_type:
        include_terms.insert(0, product_type)
    include_terms = list(dict.fromkeys(include_terms))
    exclude_terms = list(dict.fromkeys(exclude_terms))
    category_tags = list(dict.fromkeys(category_tags))
    if not include_terms and not category_tags:
        raise ValueError(
            "alternative_search_hints must include product_type, include_terms, "
            "or category_tags"
        )
    return {
        "product_type": product_type,
        "include_terms": include_terms,
        "exclude_terms": exclude_terms,
        "category_tags": category_tags,
        "require_term_match": bool(hints.get("require_term_match", True)),
    }


def _semantic_term_match(text: Any, term: str) -> bool:
    """Match an AI term with a small singular/plural tolerance."""
    normalized_text = _normalized_food_text(text)
    normalized_term = _normalized_food_text(term)
    if not normalized_term:
        return False
    if _contains_food_term(normalized_text, normalized_term):
        return True
    if " " in normalized_term:
        return False
    term_root = normalized_term.removesuffix("s")
    return any(token.removesuffix("s") == term_root for token in normalized_text.split())


def _alternative_semantic_evidence(
    candidate: dict[str, Any], hints: dict[str, Any]
) -> dict[str, Any]:
    brand = candidate.get("brand", candidate.get("brands"))
    categories = candidate.get("categories", candidate.get("categories_tags")) or []
    text = " ".join(
        [
            str(candidate.get("product_name") or ""),
            str(brand or ""),
            " ".join(str(value) for value in categories),
        ]
    )
    matched_terms = [
        term for term in hints["include_terms"] if _semantic_term_match(text, term)
    ]
    excluded_terms = [
        term for term in hints["exclude_terms"] if _semantic_term_match(text, term)
    ]
    required_match_met = bool(matched_terms) or not hints["require_term_match"]
    return {
        "product_type": hints["product_type"],
        "matched_terms": matched_terms,
        "excluded_terms": excluded_terms,
        "required_match_met": required_match_met,
        "is_semantically_eligible": required_match_met and not excluded_terms,
    }


def find_alternative_candidates(
    product_data: dict[str, Any],
    restriction_profile: dict[str, Any] | None = None,
    limit: int = 5,
    alternative_goal: dict[str, Any] | None = None,
    alternative_search_hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Supply same-category candidates; the AI chooses the final alternative."""
    if not 1 <= limit <= 10:
        raise ValueError("alternative limit must be between 1 and 10")
    goal = _normalize_alternative_goal(alternative_goal)
    semantic_hints = _normalize_alternative_search_hints(alternative_search_hints)
    if semantic_hints is None:
        return {
            "status": "needs_search_hints",
            "reason": (
                "The AI must supply a product type, include terms, or category tags "
                "before alternatives can be treated as meaningful substitutes"
            ),
            "category_used": None,
            "requested_goal": goal,
            "alternative_search_hints": None,
            "preference_matched_candidates": [],
            "compatible_candidates": [],
            "unverified_candidates": [],
            "rejected_candidate_count": 0,
            "semantic_rejected_candidate_count": 0,
        }
    ranking_basis = (
        f"AI goal: {goal['direction']} {goal['nutrient']} per 100g; then Nutri-Score and NOVA"
        if goal
        else "Nutri-Score then NOVA; AI makes final selection"
    )

    categories = semantic_hints["category_tags"] or [
        str(value) for value in product_data.get("categories") or [] if value
    ]
    if not categories:
        return {
            "status": "no_category_data",
            "category_used": None,
            "requested_goal": goal,
            "alternative_search_hints": semantic_hints,
            "ranking_basis": ranking_basis,
            "preference_matched_candidates": [],
            "compatible_candidates": [],
            "unverified_candidates": [],
            "rejected_candidate_count": 0,
            "semantic_rejected_candidate_count": 0,
        }

    fields = (
        "code,product_name,brands,quantity,nutriscore_grade,nova_group,"
        "categories_tags"
    )
    search_hits: list[dict[str, Any]] = []
    category_used = None
    last_error: Exception | None = None
    for category in reversed(categories):
        safe_category = category.replace('"', "")
        try:
            response = requests.get(
                SEARCH_URL,
                params={
                    "q": f'categories_tags:"{safe_category}"',
                    "page_size": min(max(limit * 6, 20), 50),
                    "fields": fields,
                },
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            continue
        search_hits = payload.get("hits") or []
        if search_hits:
            category_used = category
            break

    if not search_hits:
        if last_error:
            raise FoodDatabaseError(f"Alternative search failed: {last_error}")
        return {
            "status": "no_candidates",
            "category_used": None,
            "requested_goal": goal,
            "alternative_search_hints": semantic_hints,
            "ranking_basis": ranking_basis,
            "preference_matched_candidates": [],
            "compatible_candidates": [],
            "unverified_candidates": [],
            "rejected_candidate_count": 0,
            "semantic_rejected_candidate_count": 0,
        }

    original_barcode = str(product_data.get("barcode") or "")
    original_identity = (
        _normalized_food_text(product_data.get("product_name")),
        _normalized_food_text(product_data.get("brand")),
    )
    unique_hits = []
    seen_codes = set()
    semantic_rejected_count = 0
    for hit in sorted(search_hits, key=_alternative_sort_key):
        try:
            code = normalize_barcode(hit.get("code"))
        except ValueError:
            continue
        if code == original_barcode or code in seen_codes:
            continue
        seen_codes.add(code)
        hit_identity = (
            _normalized_food_text(hit.get("product_name")),
            _normalized_food_text(_brand_text(hit.get("brands"))),
        )
        if hit_identity == original_identity:
            continue
        semantic_evidence = _alternative_semantic_evidence(hit, semantic_hints)
        if semantic_evidence["excluded_terms"] or (
            semantic_hints["require_term_match"]
            and not semantic_evidence["matched_terms"]
        ):
            semantic_rejected_count += 1
            continue
        unique_hits.append((code, hit, semantic_evidence))

    compatible: list[dict[str, Any]] = []
    unverified: list[dict[str, Any]] = []
    rejected_count = 0
    hydration_limit = min(len(unique_hits), max(limit * 3, 8))

    def hydrate_candidate(code: str) -> dict[str, Any] | None:
        try:
            return get_product_for_ai(
                code, restriction_profile=restriction_profile
            )
        except (ProductNotFoundError, FoodDatabaseError):
            return None

    hydrated: list[dict[str, Any]] = []
    selected_hits = unique_hits[:hydration_limit]
    with ThreadPoolExecutor(max_workers=min(4, len(selected_hits) or 1)) as executor:
        futures = {
            executor.submit(hydrate_candidate, code): search_evidence
            for code, _, search_evidence in selected_hits
        }
        for future in as_completed(futures):
            candidate = future.result()
            if candidate is None:
                continue
            candidate["alternative_match"] = _alternative_semantic_evidence(
                candidate, semantic_hints
            )
            if candidate["alternative_match"]["excluded_terms"] or (
                semantic_hints["require_term_match"]
                and not candidate["alternative_match"]["matched_terms"]
            ):
                semantic_rejected_count += 1
                continue
            hydrated.append(candidate)

    for candidate in hydrated:
        candidate["health_comparison"] = _health_comparison(product_data, candidate)
        candidate["preference_comparison"] = _preference_comparison(
            product_data, candidate, goal
        )

        restriction_check = candidate.get("restriction_check")
        if restriction_check and restriction_check["status"] == "incompatible":
            rejected_count += 1
            continue
        if restriction_check and restriction_check["status"] == "uncertain":
            unverified.append(candidate)
        else:
            compatible.append(candidate)

    def candidate_rank(candidate: dict[str, Any]) -> tuple[int, float, int, int]:
        comparison = candidate.get("preference_comparison") or {}
        status_rank = {
            "meets_goal": 0,
            "unknown": 1,
            "does_not_meet_goal": 2,
        }.get(comparison.get("status"), 1)
        difference = comparison.get("difference")
        if not isinstance(difference, (int, float)):
            goal_improvement = float("inf")
        elif goal and goal["direction"] == "more":
            goal_improvement = -difference
        else:
            goal_improvement = difference
        scores = candidate.get("scores") or {}
        nutri_rank = -NUTRISCORE_RANK.get(
            str(scores.get("nutriscore_grade") or "").casefold(), 0
        )
        nova = scores.get("nova_group")
        nova_rank = int(nova) if isinstance(nova, (int, float)) else 99
        return (status_rank, goal_improvement, nutri_rank, nova_rank)

    compatible.sort(key=candidate_rank)
    unverified.sort(key=candidate_rank)
    preference_matched = [
        candidate
        for candidate in compatible
        if (candidate.get("preference_comparison") or {}).get("status")
        == "meets_goal"
    ]

    return {
        "status": "ok" if compatible or unverified else "no_eligible_candidates",
        "category_used": category_used,
        "requested_goal": goal,
        "alternative_search_hints": semantic_hints,
        "ranking_basis": ranking_basis,
        "preference_matched_candidates": preference_matched[:limit],
        "compatible_candidates": compatible[:limit],
        "unverified_candidates": unverified[:limit],
        "rejected_candidate_count": rejected_count,
        "semantic_rejected_candidate_count": semantic_rejected_count,
    }


def main() -> None:
    """Command-line smoke test: print the exact dictionary sent to the AI."""
    parser = argparse.ArgumentParser(description="Fetch food data for the AI pipeline")
    lookup = parser.add_mutually_exclusive_group(required=True)
    lookup.add_argument("--query", help="Complete product description typed by the user")
    lookup.add_argument("--name", help="Product name captured from the webpage")
    lookup.add_argument("--barcode", help="Exact 8, 12, 13, or 14-digit barcode")
    parser.add_argument("--brand", help="Optional brand; strongly recommended for name search")
    parser.add_argument("--size", help="Optional package size, for example '355 ml' or '12 fl oz'")
    parser.add_argument(
        "--avoid",
        action="append",
        default=[],
        help="Ingredient exclusion supplied by the AI; repeat for multiple terms",
    )
    parser.add_argument(
        "--allow-traces",
        action="store_true",
        help="Do not reject products based only on may-contain/trace fields",
    )
    parser.add_argument(
        "--alternatives",
        type=int,
        default=0,
        metavar="N",
        help="Include up to N same-category candidates for the AI to consider",
    )
    parser.add_argument(
        "--ai-candidates",
        action="store_true",
        help="Return an evidence-rich candidate set instead of auto-selecting one query result",
    )
    parser.add_argument(
        "--hydrate",
        type=int,
        default=3,
        metavar="N",
        help="With --ai-candidates, retrieve full records for the top N candidates",
    )
    parser.add_argument(
        "--alternative-nutrient",
        help="AI-requested nutrient preference, for example fiber or sugar",
    )
    parser.add_argument(
        "--alternative-direction",
        choices=("more", "less"),
        help="Whether the AI wants more or less of the requested nutrient",
    )
    parser.add_argument(
        "--alternative-type",
        help="AI-supplied substitute type, for example cola or gummy candy",
    )
    parser.add_argument(
        "--alternative-include",
        action="append",
        default=[],
        help="Allowed alternative name/category term; repeat for multiple terms",
    )
    parser.add_argument(
        "--alternative-exclude",
        action="append",
        default=[],
        help="Irrelevant alternative term to reject; repeat for multiple terms",
    )
    parser.add_argument(
        "--alternative-category",
        action="append",
        default=[],
        help="Specific Open Food Facts category tag selected by the AI",
    )
    args = parser.parse_args()
    restriction_profile = None
    if args.avoid:
        restriction_profile = {
            "avoid_ingredients": args.avoid,
            "exclude_traces": not args.allow_traces,
        }
    alternative_goal = None
    if args.alternative_nutrient or args.alternative_direction:
        if not (args.alternative_nutrient and args.alternative_direction):
            parser.error(
                "--alternative-nutrient and --alternative-direction must be used together"
            )
        alternative_goal = {
            "nutrient": args.alternative_nutrient,
            "direction": args.alternative_direction,
        }
    alternative_search_hints = None
    if (
        args.alternative_type
        or args.alternative_include
        or args.alternative_exclude
        or args.alternative_category
    ):
        alternative_search_hints = {
            "product_type": args.alternative_type,
            "include_terms": args.alternative_include,
            "exclude_terms": args.alternative_exclude,
            "category_tags": args.alternative_category,
        }

    try:
        if args.query and args.ai_candidates:
            result = search_products_for_ai(
                args.query,
                search_hints={"brand": args.brand} if args.brand else None,
                restriction_profile=restriction_profile,
                hydrate_limit=args.hydrate,
            )
        elif args.query:
            result = get_product_by_query_for_ai(
                args.query,
                args.brand,
                restriction_profile=restriction_profile,
                alternative_limit=args.alternatives,
                alternative_goal=alternative_goal,
                alternative_search_hints=alternative_search_hints,
            )
        elif args.name:
            result = get_product_by_name_for_ai(
                args.name,
                args.brand,
                package_size=args.size,
                restriction_profile=restriction_profile,
            )
        else:
            result = get_product_for_ai(
                args.barcode, restriction_profile=restriction_profile
            )
    except (ValueError, FoodDatabaseError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
