"""Lucky Bite: a local web page that runs the data feeder and the ML models together.

Run from the repo root:

    python3 -m pip install -r requirements.txt      # only `requests`
    python3 demo_app.py                              # then open http://localhost:8000

Type a product name or a barcode, tick the user's restrictions, and the page shows:
  * the matched product (live from Open Food Facts via food_db_adapter.py),
  * food group, health score (Yuka scale) and safe / not safe / "check the label" per restriction (ml/),
  * up to 3 healthier substitutes from the same subcategory that pass the restrictions.

If Open Food Facts can't be reached, it still answers from the model table (offline mode).
Uses only the Python standard library plus `requests` (already required by the feeder).
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from ml.feeder_bridge import _db, add_model_predictions, live_predictions, to_model_restrictions  # noqa: E402
from ml.product_lookup import RESTRICTIONS  # noqa: E402

try:  # the feeder needs `requests`; the demo still runs offline without it
    import food_db_adapter as feeder
except Exception as exc:  # pragma: no cover
    feeder = None
    FEEDER_IMPORT_ERROR = str(exc)
else:
    FEEDER_IMPORT_ERROR = None

PAGE = os.path.join(ROOT, "demo", "index.html")
BARCODE_RE = re.compile(r"^\d{8,14}$")
URL_RE = re.compile(r"^https?://", re.I)
STOPWORDS = {"and", "with", "the", "of", "in", "a", "an", "for", "to", "oz", "ct", "pk", "pack", "fl", "lb", "g", "ml"}
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


def _slug_name(path: str) -> str | None:
    """Product name from a store URL path, e.g. Target /p/siete-sour-cream-...-5-5oz/-/A-94742816,
    Walmart /ip/<slug>/<id>, Amazon /<slug>/dp/<asin>, Kroger /p/<slug>/<upc>."""
    parts = [x for x in path.split("/") if x]
    for marker in ("p", "ip", "product", "products"):
        if marker in parts:
            i = parts.index(marker)
            if i + 1 < len(parts) and "-" in parts[i + 1]:
                return parts[i + 1]
    if "dp" in parts and parts.index("dp") > 0:
        return parts[parts.index("dp") - 1]
    hyph = [x for x in parts if x.count("-") >= 2]
    return max(hyph, key=len) if hyph else None


def read_retailer_url(url: str, html: str | None = None) -> dict:
    """Turn a supermarket/retailer product link into a barcode or a product name, and keep what
    the page says about the product (ingredients, allergen warning, nutrition panel) for the live models.
    1) a 12-14 digit UPC/EAN in the URL (e.g. Kroger), 2) the page's structured data
    (gtin/upc, product name, brand), 3) the product name in the URL itself."""
    from urllib.parse import unquote, urlparse as _up
    from ml.store_page import parse_store_page
    u = _up(url)
    info: dict = {"url": url, "store": u.netloc.replace("www.", ""), "barcode": None, "name": None,
                  "brand": None, "how": None, "page_read": False}
    m = re.search(r"(?<!\d)(\d{12,14})(?!\d)", u.path)
    if m:
        info.update(barcode=m.group(1), how="barcode in link")
    if html is None:     # the browser extension sends the page it already has; otherwise fetch it
        try:
            import requests
            r = requests.get(url, headers={"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=6)
            html = r.text if r.ok else ""
        except Exception:
            html = ""
    if html:
        page = parse_store_page(html, url)
        info["page_read"] = True
        if not info["barcode"] and page["barcode"]:
            info.update(barcode=page["barcode"], how="barcode on page")
        if page["name"]:
            info["name"] = page["name"]
            info["how"] = info["how"] or "product name on page"
        info["brand"] = page["brand"]
        for k in ("ingredients", "warning", "serving_g", "nutrients_per_serving", "nutrients_100g"):
            info[k] = page[k]
    if not info["name"]:
        slug = _slug_name(unquote(u.path))
        if slug:
            name = re.sub(r"(\d)-(\d)", r"\1.\2", slug)          # 5-5oz -> 5.5oz
            name = re.sub(r"[-_]+", " ", name).strip()
            info["name"] = re.sub(r"\s+\b(?=[a-z0-9]{10}\b)(?=[a-z0-9]*\d)[a-z0-9]{10}$", "", name, flags=re.I)  # drop ASIN ids
            info["how"] = info["how"] or "product name in link"
    return info


def _live_product(page: dict, wanted: list[str]) -> dict:
    """Product card for an item that is in no database: the models predict from the store page."""
    n = page.get("nutrients_100g") or {}
    product = {
        "barcode": page.get("barcode") or "", "product_name": page.get("name"), "brand": page.get("brand"),
        "source": f"{page.get('store')} product page (live prediction)",
        "ingredients": {"text": page.get("ingredients")} if page.get("ingredients") else None,
        "allergen_warning": page.get("warning"),
        "nutrition_per_100g": {"sugars_g": n.get("sugars_100g"), "salt_g": n.get("salt_100g"),
                               "energy_kcal": n.get("energy-kcal_100g")},
        "scores": {},
        "model_predictions": live_predictions(page, wanted),
    }
    return product


def _offline_product(code: str) -> dict:
    """Minimal product card built from the model table when the live feeder is unavailable."""
    p = _db().lookup(code)
    if p is None:
        return {"barcode": code, "product_name": None, "source": "not found"}
    return {"barcode": p["code"], "product_name": p["product_name"], "brand": p["brands"],
            "source": "model table (offline)"}


def _offline_name_search(query: str, limit: int = 5) -> list[dict]:
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower())
             if len(w) > 1 and w not in STOPWORDS and not any(ch.isdigit() for ch in w)]
    if not words:
        return []
    import math
    rows = [(row, f'{row["product_name"]} {row["brands"]}'.lower())
            for code, row in _db().products.items() if code == row["code"] and row.get("us") == "1"]
    # rare words (a brand like "cheerios") count for more than common ones ("cereal", "free")
    df = {w: sum(w in name for _, name in rows) for w in words}
    idf = {w: math.log((len(rows) + 1) / (df[w] + 1)) for w in words}
    total = sum(idf.values()) or 1.0
    hits = []
    for row, name in rows:
        sc = sum(idf[w] for w in words if w in name)
        if sc >= 0.5 * total:
            pname = (row["product_name"] or "").lower()
            hits.append((-sc, -sum(idf[w] for w in words if w in pname), row["yuka_score"] is None, len(pname), row))
    hits.sort(key=lambda h: h[:4])
    hits = [h[4] for h in hits]
    return [_offline_product(r["code"]) for r in hits[:limit]]


def _short(exc: Exception) -> str:
    msg = str(exc)
    if "Could not reach" in msg or "Max retries" in msg or "Proxy" in msg:
        return "Open Food Facts can't be reached, so this answer comes from the model table only (offline mode)."
    return f"Open Food Facts: {msg[:200]}"


OFF_NUT = {"calories_kcal": "energy-kcal_100g", "fat_g": "fat_100g", "saturated_fat_g": "saturated-fat_100g",
           "carbohydrates_g": "carbohydrates_100g", "sugars_g": "sugars_100g", "fiber_g": "fiber_100g",
           "protein_g": "proteins_100g", "salt_g": "salt_100g"}


def _best_ingredients(db_text: str | None, page_text: str | None) -> str | None:
    if ingredients_usable(db_text):
        return db_text
    return page_text or repair_ingredients(db_text) or db_text


def _repaired_page(product: dict) -> dict | None:
    """The database's own ingredient list with its typos fixed, in the shape of a store page."""
    fixed = repair_ingredients((product.get("ingredients") or {}).get("text"))
    if not fixed:
        return None
    al = product.get("allergens") or {}
    warn = " ".join(x for x in (al.get("declared_text"), al.get("may_contain_text")) if x)
    return {"ingredients": fixed, "warning": warn, "store": "Open Food Facts", "url": None,
            "label": "the Open Food Facts ingredient list (typos fixed)"}


def _page_from_off(product: dict, page: dict | None) -> dict:
    """What the live models need, from an Open Food Facts record; gaps filled from the store page."""
    page = page or {}
    al = product.get("allergens") or {}
    nut = {v: (product.get("nutrition_per_100g") or {}).get(k) for k, v in OFF_NUT.items()}
    nut = {k: v for k, v in nut.items() if v is not None}
    return {"name": product.get("product_name") or page.get("name"), "brand": product.get("brand") or page.get("brand"),
            "ingredients": _best_ingredients((product.get("ingredients") or {}).get("text"), page.get("ingredients")),
            "warning": " ".join(x for x in (al.get("declared_text"), al.get("may_contain_text"), page.get("warning")) if x),
            "nutrients_100g": nut or page.get("nutrients_100g") or {}}


def _apply_live(product: dict, page_like: dict, wanted: list[str]) -> None:
    """Replace a 'not in the model table' answer with a live prediction (label overrides still apply)."""
    from ml.feeder_bridge import _label_not_safe
    mp = live_predictions(page_like, wanted)
    overrides = {}
    for r, tag in _label_not_safe(product).items():
        if r in mp["restriction_flags"] and mp["restriction_flags"][r] != "not safe":
            overrides[r] = {"model_said": mp["restriction_flags"][r], "label_tag": tag}
            mp["restriction_flags"][r] = "not safe"
    mp["label_overrides"] = overrides
    product["model_predictions"] = mp


_WORD = re.compile(r"[^\W\d_]+")


def ingredients_usable(text: str | None) -> bool:
    """True if an ingredient list can be trusted for the diet / allergy rules: an English list of 3+ items
    whose words the models know. Missing, one-line or garbled lists (OCR errors like "pótasshum",
    another language) are not usable, so the retailer's list is fetched instead."""
    s = (text or "").strip()
    if len(s) < 15 or len(re.findall(r"[,;]", s)) < 2:
        return False
    from ml.feeder_bridge import _live
    vocab = _live().diet_feat.ni
    words = [w.lower() for w in _WORD.findall(s) if len(w) > 1]
    if not words or any(any(ord(c) > 127 for c in w) for w in words):
        return False
    return sum(w in vocab for w in words) / len(words) >= 0.85


def repair_ingredients(text: str | None) -> str | None:
    """Fix OCR typos in an English ingredient list ("ašpartame, pótasshum benzoate" -> "aspartame, potassium
    benzoate"): accents are dropped, then a word the models don't know is replaced by the closest known word.
    Returns the fixed list if it is now usable, else None (another language or too garbled)."""
    import difflib
    import unicodedata
    s = (text or "").strip()
    if not s:
        return None
    from ml.feeder_bridge import _live
    vocab = _live().diet_feat.ni
    words = sorted({w for w in vocab if " " not in w and len(w) > 3})

    def fix(m):
        w = m.group(0)
        plain = unicodedata.normalize("NFKD", w).encode("ascii", "ignore").decode()
        low = plain.lower()
        if len(low) > 3 and low not in vocab:
            best = difflib.get_close_matches(low, words, n=1, cutoff=0.8)
            if best:
                low = best[0]
        return low.capitalize() if w[:1].isupper() else low
    fixed = _WORD.sub(fix, s)
    return fixed if ingredients_usable(fixed) else None


def use_retailer_ingredients(product: dict, page: dict, wanted: list[str]) -> None:
    """The database has no usable ingredient list: answer the diet / allergy flags from the retailer's.
    Rule-based answers from the retailer list (an allergen in the list or in its "Contains" line, an animal
    ingredient, a full plant-only list) replace the table's; the model's guesses only fill "check the label".
    An allergen the Open Food Facts label declares stays "not safe"."""
    from ml.feeder_bridge import _label_not_safe, _live
    mp = product.get("model_predictions") or {}
    if mp.get("status") != "ok":
        return
    name = " ".join(x for x in (product.get("brand") or page.get("brand"), product.get("product_name") or page.get("name")) if x)
    live = _live().flags(name, page.get("ingredients") or "", page.get("warning") or "")
    label = _label_not_safe(product)
    store = page.get("store") or "retailer"
    src = page.get("label") or f"the {store} ingredient list"
    flags = mp["restriction_flags"]
    reasons = mp.setdefault("restriction_reasons", {}) or {}
    mp["restriction_reasons"] = reasons
    changed = {}
    for r in list(flags):
        verdict, why = live[r]
        from_rule = not why.startswith("model")
        if r in label or verdict == "unknown" or verdict == flags[r]:
            if verdict == flags[r] and from_rule:
                reasons[r] = f"{why}, from {src}"
            continue
        if from_rule or flags[r] == "unknown":
            changed[r] = {"model_said": flags[r], "page_said": verdict, "reason": why}
            flags[r] = verdict
            reasons[r] = f"{why}, from {src}"
    mp["retailer_overrides"] = changed
    product["ingredients"] = {**(product.get("ingredients") or {}), "text": page["ingredients"], "source": page.get("url")}
    if page.get("warning") and not product.get("allergen_warning"):
        product["allergen_warning"] = page["warning"]
    product["ingredients_from"] = {"store": store, "url": page.get("url")}


def _has_facts(page: dict | None) -> bool:
    return bool(page and (page.get("ingredients") or page.get("nutrients_100g") or page.get("warning")))


def search(query: str, restrictions: list[str], html: str | None = None) -> dict:
    """Order: 1) the databases (Open Food Facts live, then the model table),
    2) the ML models on what the store page (or the Open Food Facts record) says."""
    t0 = time.time()
    query = query.strip()
    wanted = to_model_restrictions(restrictions)
    out: dict = {"query": query, "restrictions": wanted, "candidates": [], "warnings": []}
    page = None

    if feeder is None:
        out["warnings"].append(f"Live feeder unavailable ({FEEDER_IMPORT_ERROR}); answering from the model table.")

    if URL_RE.match(query):
        page = read_retailer_url(query, html)
        out["from_link"] = {k: page.get(k) for k in ("url", "store", "barcode", "name", "brand", "how", "page_read")}
        out["from_link"]["page_facts"] = [x for x, k in (("ingredients", "ingredients"), ("allergen warning", "warning"),
                                          ("nutrition panel", "nutrients_100g")) if page.get(k)]
        if page["barcode"]:
            query = page["barcode"]
        elif page["name"]:
            query = page["name"]
        else:
            out["status"] = "no_candidates"
            out["warnings"].append("Couldn't find a product name or barcode in that link.")
            out["seconds"] = round(time.time() - t0, 2)
            return out

    if BARCODE_RE.match(query):
        out["mode"] = "barcode"
        product, off_missing = None, False
        if feeder is not None:
            try:
                product = feeder.get_product_for_ai(query)
            except Exception as exc:
                if type(exc).__name__ == "ProductNotFoundError":
                    off_missing = True
                else:
                    out["warnings"].append(_short(exc))
        if product is not None:                                   # 1a) in Open Food Facts
            add_model_predictions(product, wanted)
            if product["model_predictions"].get("status") != "ok":
                _apply_live(product, _page_from_off(product, page), wanted)
                if page and page.get("ingredients") and _best_ingredients((product.get("ingredients") or {}).get("text"), page["ingredients"]) == page["ingredients"]:
                    product["ingredients"] = {"text": page["ingredients"], "source": page.get("url")}
                    product["ingredients_from"] = {"store": page.get("store"), "url": page.get("url")}
                out["warnings"].append("In Open Food Facts but not in the model table: food group, health score and "
                                       "flags are predicted live from its ingredients and nutrition.")
            out["status"] = "found"
        elif _db().lookup(query) is not None:                     # 1b) in the model table
            product = _offline_product(query)
            add_model_predictions(product, wanted)
            out["status"] = "found"
        elif _has_facts(page):                                    # 2) in no database: predict from the store page
            product = _live_product(page, wanted)
            out["status"] = "predicted"
        else:
            product = _offline_product(query)
            add_model_predictions(product, wanted)
            out["status"] = "not_found"
            if off_missing and page is not None:
                out["warnings"].append("Not in Open Food Facts, and the store page didn't show ingredients or nutrition to predict from.")
        if out["status"] == "found" and product["model_predictions"].get("status") == "ok" \
                and not ingredients_usable((product.get("ingredients") or {}).get("text")):
            # 3) the database has no usable ingredient list: use the store page's (when a link was given),
            #    else the database's own list with its typos fixed. (Looking a barcode up on Target / Walmart
            #    is not possible: their search pages answer scripts with a robot check.)
            shop = page if (page or {}).get("ingredients") else _repaired_page(product)
            if shop:
                use_retailer_ingredients(product, shop, wanted)
        out["candidates"].append({"rank": 1, "confidence": "barcode", "product": product})
    else:
        out["mode"] = "name"
        result = None
        if feeder is not None:
            try:
                result = feeder.search_products_for_ai(query, limit=5, hydrate_limit=3)
            except Exception as exc:
                out["warnings"].append(_short(exc))
        if result is not None:
            out["status"] = result.get("status")
            out["message"] = result.get("ai_instruction")
            for cand in result.get("candidates", []):
                product = cand.get("product") or {   # not fetched in full: use the search hit
                    "barcode": cand.get("barcode"), "product_name": cand.get("product_name"),
                    "brand": cand.get("brand"), "package": {"display_size": cand.get("package_size")},
                    "source": "Open Food Facts search (details not fetched)",
                }
                add_model_predictions(product, wanted)
                if product["model_predictions"].get("status") != "ok" and cand.get("product"):
                    _apply_live(product, _page_from_off(product, None), wanted)   # fetched but not in the table
                out["candidates"].append({"rank": cand.get("rank"), "confidence": cand.get("confidence"),
                                          "match_score": cand.get("match_score"),
                                          "retrieval_status": cand.get("retrieval_status"), "product": product})
            # Barcodes are US products: prefer matches the models cover, and if the live search
            # found none, add the best US matches from the model table.
            def _us(c):  # barcodes are US products: a match counts only if the table knows it and it's sold in the US
                row = _db().lookup(c["product"].get("barcode") or "")
                return c["product"]["model_predictions"].get("status") == "ok" and bool(row and row["sold_in_us"])
            covered = [c for c in out["candidates"] if _us(c)]
            if not covered and not _has_facts(page):
                seen = {c["product"].get("barcode") for c in out["candidates"]}
                for product in _offline_name_search(query, limit=3):
                    if product["barcode"] not in seen:
                        add_model_predictions(product, wanted)
                        covered.append({"rank": None, "confidence": "model table match", "product": product})
                if covered:
                    out["warnings"].append("Open Food Facts' best matches aren't US products the models cover; "
                                           "showing the closest US matches from the model table first.")
            rest = [c for c in out["candidates"] if c not in covered]
            out["candidates"] = covered + rest
            top = out["candidates"][0]["product"] if out["candidates"] else None
            if top and top.get("barcode") and top["model_predictions"].get("status") == "ok" and not _has_facts(page) \
                    and not ingredients_usable((top.get("ingredients") or {}).get("text")):
                shop = _repaired_page(top)
                if shop:
                    use_retailer_ingredients(top, shop, wanted)
        else:
            for i, product in enumerate(_offline_name_search(query), 1):
                add_model_predictions(product, wanted)
                out["candidates"].append({"rank": i, "confidence": "offline match", "product": product})
            out["status"] = "candidate_set" if out["candidates"] else "no_candidates"
        # a store link with no barcode: unless the database has a confident match, the page itself comes first
        if _has_facts(page):
            live = {"rank": None, "confidence": "store page", "product": _live_product(page, wanted)}
            sure = [c for c in out["candidates"] if c.get("confidence") == "high"
                    and c["product"]["model_predictions"].get("status") == "ok"]
            if sure:
                out["candidates"].append(live)
            else:
                out["candidates"].insert(0, live)
                out["status"] = "predicted"
                if len(out["candidates"]) > 1:
                    out["warnings"].append("No confident database match for this link, so the answer is predicted "
                                           "from the store page. Possible database matches are listed below.")

    out["seconds"] = round(time.time() - t0, 2)
    return out


_WHERE_CACHE: dict = {}


def where_to_buy(code: str, name: str, brand: str) -> dict:
    """A retailer page for a recommended product. Tries Walmart's search by barcode (a direct product
    link when it finds the item), otherwise gives search links at Target, Walmart and Whole Foods."""
    from urllib.parse import quote_plus
    key = (code, name)
    if key in _WHERE_CACHE:
        return _WHERE_CACHE[key]
    upc = (code or "").lstrip("0")
    upc = upc.zfill(12) if len(upc) <= 12 else upc
    q = quote_plus(" ".join(x for x in (brand, name) if x)[:120])
    by_code = upc if upc.isdigit() and len(upc) in (12, 13) else q
    out = {"found": None, "search": [
        {"store": "Target", "url": f"https://www.target.com/s?searchTerm={by_code}"},
        {"store": "Walmart", "url": f"https://www.walmart.com/search?q={by_code}"},
        {"store": "Whole Foods", "url": f"https://www.wholefoodsmarket.com/search?text={q}"},
    ]}
    if upc.isdigit():
        try:
            import requests
            r = requests.get(f"https://www.walmart.com/search?q={upc}", timeout=5,
                             headers={"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"})
            m = re.search(r'"canonicalUrl"\s*:\s*"(/ip/[^"?]+)', r.text) if r.ok else None
            if m:
                out["found"] = {"store": "Walmart", "url": "https://www.walmart.com" + m.group(1)}
        except Exception:
            pass
    _WHERE_CACHE[key] = out
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802
        """/api/page: the Lucky Bite browser extension sends the store page the user is looking at
        ({"url", "html", "r": [restrictions]}), so the page is read exactly as the user sees it."""
        if urlparse(self.path).path != "/api/page":
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 15_000_000:
                raise ValueError("page too large")
            req = json.loads(self.rfile.read(n) or b"{}")
            url = str(req.get("url") or "")
            if not URL_RE.match(url):
                raise ValueError("url must be a web link")
            body = json.dumps(search(url, [str(x) for x in req.get("r") or []], req.get("html")), default=str).encode()
            self._send(200, body, "application/json")
        except Exception as exc:
            self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        if url.path in ("/", "/index.html"):
            with open(PAGE, "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif url.path == "/api/search":
            qs = parse_qs(url.query)
            q = (qs.get("q") or [""])[0]
            r = [x for x in (qs.get("r") or [""])[0].split(",") if x]
            if not q.strip():
                self._send(400, b'{"error":"empty query"}', "application/json")
                return
            try:
                body = json.dumps(search(q, r), default=str).encode()
                self._send(200, body, "application/json")
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")
        elif url.path in ("/terms", "/terms.html"):
            with open(os.path.join(ROOT, "demo", "terms.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif url.path in ("/app", "/app/", "/app.html"):
            with open(os.path.join(ROOT, "demo", "app.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif url.path in ("/logo.png", "/icon.png", "/icon-180.png", "/wordmark.png"):
            with open(os.path.join(ROOT, "demo", url.path.lstrip("/")), "rb") as f:
                self._send(200, f.read(), "image/png")
        elif url.path == "/manifest.json":
            manifest = {"name": "Lucky Bite", "short_name": "Lucky Bite", "start_url": "/app", "display": "standalone",
                        "background_color": "#ffffff", "theme_color": "#1b915c",
                        "icons": [{"src": "/icon.png", "sizes": "512x512", "type": "image/png"},
                                  {"src": "/icon-180.png", "sizes": "180x180", "type": "image/png"}]}
            self._send(200, json.dumps(manifest).encode(), "application/manifest+json")
        elif url.path == "/api/where":
            qs = parse_qs(url.query)
            g = lambda k: (qs.get(k) or [""])[0]
            self._send(200, json.dumps(where_to_buy(g("code"), g("name"), g("brand"))).encode(), "application/json")
        elif url.path == "/api/restrictions":
            self._send(200, json.dumps(RESTRICTIONS).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def log_message(self, fmt, *args):  # quieter console
        sys.stderr.write("  " + fmt % args + "\n")


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    print("Loading model table (about 8 s)...", flush=True)
    t = time.time(); _db(); __import__("ml.feeder_bridge", fromlist=["_live"])._live(); print(f"Ready in {time.time()-t:.1f} s.", flush=True)
    if FEEDER_IMPORT_ERROR:
        print(f"Note: live feeder unavailable ({FEEDER_IMPORT_ERROR}). Offline mode.")
    # LB_PHONE=1 also serves the app to phones on the same Wi-Fi
    host = "0.0.0.0" if os.environ.get("LB_PHONE") == "1" else "127.0.0.1"
    print(f"Website: http://localhost:{port}    Phone app: http://localhost:{port}/app  (Ctrl+C to stop)", flush=True)
    if host == "0.0.0.0":
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close()
            print(f"On your phone (same Wi-Fi): http://{ip}:{port}/app", flush=True)
        except OSError:
            pass
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
