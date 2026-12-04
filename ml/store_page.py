"""Read what a supermarket product page says about a product: name, brand, barcode,
ingredient list, allergen warning ("Contains: Milk") and the nutrition panel.

Works on the page HTML alone (standard library only). Tested on Target and Walmart pages;
other stores fall back to generic JSON keys and the visible text.

    from ml.store_page import parse_store_page
    info = parse_store_page(html, url)
    info["nutrients_100g"]   # {'energy-kcal_100g': 500.0, 'fat_100g': 25.0, ...} per 100 g, like Open Food Facts
"""
from __future__ import annotations

import html as _html
import json
import re

# label names on US nutrition panels -> Open Food Facts per-100 g columns
NUTRIENT_NAMES = [
    (r"calories|energy", "energy-kcal_100g"),
    (r"total fat|fat", "fat_100g"),
    (r"saturated fat|saturated", "saturated-fat_100g"),
    (r"total carbohydrates?|carbohydrates?|total carbs?|carbs", "carbohydrates_100g"),
    (r"total sugars?|sugars?", "sugars_100g"),
    (r"dietary fiber|fiber|fibre", "fiber_100g"),
    (r"proteins?", "proteins_100g"),
    (r"sodium", "salt_100g"),           # converted: salt g = sodium mg x 2.5 / 1000
]
_NUT_RE = [(re.compile(r"^(?:" + a + r")$", re.I), b) for a, b in NUTRIENT_NAMES]


def _unjson(s: str) -> str:
    try:
        return json.loads('"' + s + '"')
    except Exception:
        return s


def _text(html: str) -> str:
    """Visible text of the page, one space between tags."""
    h = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
    h = re.sub(r"(?s)<[^>]+>", " ", h)
    return re.sub(r"\s+", " ", _html.unescape(h)).strip()


def _num(v) -> float | None:
    if v is None:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", str(v).replace(",", ""))
    return float(m.group(1)) if m else None


def _unit(v, default: str) -> str:
    m = re.search(r"\d\s*(mg|mcg|µg|kcal|cal|g)\b", str(v), re.I)
    return m.group(1).lower() if m else default


def _col(name: str) -> str | None:
    n = re.sub(r"\s+", " ", name.strip().lower())
    if "added" in n or "trans" in n or "poly" in n or "mono" in n or "from fat" in n:
        return None
    for r, c in _NUT_RE:
        if r.match(n):
            return c
    return None


def _json_nutrients(html: str) -> dict[str, tuple[float, str]]:
    """{column: (amount, unit)} from JSON objects like {"name":"Total Fat","quantity":7,"unit_of_measurement":"g"}
    (Target) or {"name":"Total Fat","amount":"7g"} (Walmart). The first panel on the page wins."""
    out: dict[str, tuple[float, str]] = {}
    for m in re.finditer(r'\{[^{}]{0,400}?"name"\s*:\s*"([^"]{2,40})"[^{}]{0,400}\}', html):
        col = _col(_unjson(m.group(1)))
        if not col or col in out:
            continue
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        val = None
        for k in ("quantity", "amount", "value", "displayValue"):
            if obj.get(k) not in (None, ""):
                val = obj[k]
                break
        q = _num(val)
        if q is None:
            continue
        unit = obj.get("unit_of_measurement") or obj.get("unit") or obj.get("uom") or _unit(val, "")
        out[col] = (q, str(unit).lower())
    return out


def _text_nutrients(text: str) -> dict[str, tuple[float, str]]:
    """'Total Fat 7g', 'Sodium 210mg', 'Calories 140' in the visible text."""
    out: dict[str, tuple[float, str]] = {}
    for m in re.finditer(r"\b(Calories|Total Fat|Saturated Fat|Total Carbohydrates?|Total Carbs?|Total Sugars|Sugars|"
                         r"Dietary Fiber|Protein|Sodium)\s*:?\s*(\d+(?:\.\d+)?)\s*(mg|g|kcal|cal)?\b", text, re.I):
        col = _col(m.group(1))
        if col and col not in out:
            out[col] = (float(m.group(2)), (m.group(3) or "").lower())
    return out


def _serving_g(html: str, text: str) -> float | None:
    m = re.search(r'"serving_size"\s*:\s*"?(\d+(?:\.\d+)?)"?\s*,\s*"serving_size_unit_of_measurement"\s*:\s*"(g|grams?|ml)"', html, re.I)
    if m:
        return float(m.group(1))
    for src in (html, text):
        m = re.search(r'serving size[^0-9]{0,40}?[^()]{0,40}\(\s*(\d+(?:\.\d+)?)\s*(g|ml)\s*\)', src, re.I) \
            or re.search(r'serving size"?\s*[:,]?\s*(?:"value"\s*:\s*)?"?\s*(\d+(?:\.\d+)?)\s*(g|ml)\b', src, re.I)
        if m:
            return float(m.group(1))
    return None


def per_100g(raw: dict[str, tuple[float, str]], serving_g: float | None) -> dict[str, float]:
    """Per-serving panel values -> per 100 g, Open Food Facts style. Needs the serving size in grams."""
    if not raw or not serving_g or serving_g <= 0:
        return {}
    f = 100.0 / serving_g
    out = {}
    for col, (q, unit) in raw.items():
        if col == "salt_100g":
            mg = q if unit in ("mg", "") else q * 1000.0
            out[col] = round(mg * 2.5 / 1000.0 * f, 4)
        elif col == "energy-kcal_100g":
            out[col] = round(q * f, 2)
        else:
            g = q / 1000.0 if unit == "mg" else q
            out[col] = round(g * f, 3)
    return out


def _ingredients(html: str, text: str) -> str | None:
    pats = [r'"nutrition_facts"\s*:\s*\{\s*"ingredients"\s*:\s*"((?:[^"\\]|\\.){10,})"',              # Target
            r'"ingredients"\s*:\s*\{\s*"name"\s*:\s*"Ingredients"\s*,\s*"value"\s*:\s*"((?:[^"\\]|\\.){10,})"',  # Walmart
            r'"ingredients(?:Text|_text|List)?"\s*:\s*"((?:[^"\\]|\\.){10,})"']                           # generic JSON
    for p in pats:
        m = re.search(p, html, re.I)
        if m:
            return re.sub(r"\s+", " ", _html.unescape(re.sub(r"<[^>]+>", " ", _unjson(m.group(1))))).strip()
    m = re.search(r"\bIngredients\s*:\s*(.{10,1500}?)(?:\.\s+(?:[A-Z][a-z]+ ){0,3}(?:Contains|Allergen|Nutrition|Directions|Warning)|"
                  r"\s(?:Contains|Allergens?|Nutrition Facts|Directions|Warnings?)\s*:|$)", text)
    return m.group(1).strip() if m else None


def _warning(html: str, text: str) -> str | None:
    m = re.search(r'"(?:warning|allergens?|allergenStatement|allergen_statement)"\s*:\s*"((?:[^"\\]|\\.){3,300})"', html, re.I)
    if m:
        return _unjson(m.group(1)).strip()
    m = re.search(r"\b((?:Contains|May contain|Allergens?)\s*:\s*[A-Za-z ,;&/-]{3,150})", text)
    return m.group(1).strip() if m else None


def _name(html: str) -> str | None:
    for p in (r'"product_description"\s*:\s*\{[^{}]*?"title"\s*:\s*"((?:[^"\\]|\\.)+)"',
              r'<meta[^>]+property="og:title"[^>]+content="([^"]+)"',
              r'<meta[^>]+content="([^"]+)"[^>]+property="og:title"',
              r'"@type"\s*:\s*"Product"[^{}]*?"name"\s*:\s*"((?:[^"\\]|\\.)+)"',
              r"<title>([^<]+)</title>"):
        m = re.search(p, html, re.I)
        if m:
            t = _html.unescape(_unjson(m.group(1))).strip()
            t = re.sub(r"^(Read reviews and buy|Buy)\s+", "", t)
            t = re.sub(r"\s+at Target\..*$", "", t)
            t = re.sub(r"\s*[:|\-–]\s*(Target|Walmart\.com|Amazon\.com.*|Kroger|Whole Foods Market.*)$", "", t, flags=re.I)
            if len(t) > 3 and "access denied" not in t.lower() and "robot" not in t.lower() and "navigation" not in t.lower():
                return t
    return None


def _brand(html: str) -> str | None:
    for p in (r'"primary_brand"\s*:\s*\{[^{}]*"name"\s*:\s*"([^"]+)"',
              r'"brand"\s*:\s*\{[^{}]*"name"\s*:\s*"([^"]+)"',
              r'"brand"\s*:\s*"([^"]{2,60})"'):
        m = re.search(p, html)
        if m:
            return _html.unescape(_unjson(m.group(1)))
    return None


def _barcode(html: str) -> str | None:
    m = re.search(r'"(?:gtin13|gtin12|gtin14|gtin|upc|primary_barcode)"\s*:\s*"?(\d{12,14})', html)
    return m.group(1) if m else None


def parse_store_page(html: str, url: str = "") -> dict:
    text = _text(html) if html else ""
    raw = _json_nutrients(html) if html else {}
    if len(raw) < 3:
        raw = {**_text_nutrients(text), **raw}
    serving = _serving_g(html, text) if html else None
    return {
        "url": url,
        "name": _name(html) if html else None,
        "brand": _brand(html) if html else None,
        "barcode": _barcode(html) if html else None,
        "ingredients": _ingredients(html, text) if html else None,
        "warning": _warning(html, text) if html else None,
        "serving_g": serving,
        "nutrients_per_serving": {k: v[0] for k, v in raw.items()},
        "nutrients_100g": per_100g(raw, serving),
    }


if __name__ == "__main__":  # python -m ml.store_page page.html
    import sys
    print(json.dumps(parse_store_page(open(sys.argv[1], encoding="utf8", errors="ignore").read()), indent=1))
