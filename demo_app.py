"""Lucky Bite demo: a local web page that runs the data feeder and the ML models together.

Run from the repo root:

    python3 -m pip install -r requirements.txt      # only `requests`
    python3 demo_app.py                              # then open http://localhost:8000

Type a product name or a barcode, tick the user's restrictions, and the page shows:
  * the matched product (live from Open Food Facts via food_db_adapter.py),
  * food group, Yuka score and safe / not safe / "check the label" per restriction (ml/),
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

from ml.feeder_bridge import _db, add_model_predictions, get_model_predictions_tool, to_model_restrictions  # noqa: E402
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


def read_retailer_url(url: str) -> dict:
    """Turn a supermarket/retailer product link into a barcode or a product name.
    1) a 12-14 digit UPC/EAN in the URL (e.g. Kroger), 2) the page's structured data
    (gtin/upc, product name, brand), 3) the product name in the URL itself."""
    from urllib.parse import unquote, urlparse as _up
    u = _up(url)
    info: dict = {"url": url, "store": u.netloc.replace("www.", ""), "barcode": None, "name": None,
                  "brand": None, "how": None}
    m = re.search(r"(?<!\d)(\d{12,14})(?!\d)", u.path)
    if m:
        info.update(barcode=m.group(1), how="barcode in link")
    try:
        import requests
        r = requests.get(url, headers={"User-Agent": BROWSER_UA, "Accept-Language": "en-US,en;q=0.9"}, timeout=6)
        html = r.text if r.ok else ""
    except Exception:
        html = ""
    if html and not info["barcode"]:
        g = re.search(r'"(?:gtin13|gtin12|gtin14|gtin|upc|primary_barcode)"\s*:\s*"?(\d{12,14})', html)
        if g:
            info.update(barcode=g.group(1), how="barcode on page")
    if html:
        t = (re.search(r'<meta[^>]+property="og:title"[^>]+content="([^"]+)"', html)
             or re.search(r"<title>([^<]+)</title>", html))
        if t:
            title = re.sub(r"\s*[:|\-–]\s*(Target|Walmart\.com|Amazon\.com.*|Kroger|Whole Foods Market.*)$", "",
                           t.group(1).strip(), flags=re.I)
            if len(title) > 3 and "access denied" not in title.lower() and "robot" not in title.lower():
                info["name"] = title
                info["how"] = info["how"] or "product name on page"
        b = re.search(r'"brand"\s*:\s*\{[^}]*"name"\s*:\s*"([^"]+)"', html)
        if b:
            info["brand"] = b.group(1)
    if not info["name"]:
        slug = _slug_name(unquote(u.path))
        if slug:
            name = re.sub(r"(\d)-(\d)", r"\1.\2", slug)          # 5-5oz -> 5.5oz
            info["name"] = re.sub(r"[-_]+", " ", name).strip()
            info["how"] = info["how"] or "product name in link"
    return info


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


def search(query: str, restrictions: list[str]) -> dict:
    t0 = time.time()
    query = query.strip()
    wanted = to_model_restrictions(restrictions)
    out: dict = {"query": query, "restrictions": wanted, "candidates": [], "warnings": []}

    if feeder is None:
        out["warnings"].append(f"Live feeder unavailable ({FEEDER_IMPORT_ERROR}); answering from the model table.")

    if URL_RE.match(query):
        page = read_retailer_url(query)
        out["from_link"] = page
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
        product = None
        if feeder is not None:
            try:
                product = feeder.get_product_for_ai(query)
            except Exception as exc:
                out["warnings"].append(_short(exc))
        if product is None:
            product = _offline_product(query)
        add_model_predictions(product, wanted)
        out["status"] = "found" if product.get("product_name") or product["model_predictions"]["status"] == "ok" else "not_found"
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
                out["candidates"].append({"rank": cand.get("rank"), "confidence": cand.get("confidence"),
                                          "match_score": cand.get("match_score"),
                                          "retrieval_status": cand.get("retrieval_status"), "product": product})
            # Barcodes are US products: prefer matches the models cover, and if the live search
            # found none, add the best US matches from the model table.
            covered = [c for c in out["candidates"] if c["product"]["model_predictions"].get("status") == "ok"]
            if not covered:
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
        else:
            for i, product in enumerate(_offline_name_search(query), 1):
                add_model_predictions(product, wanted)
                out["candidates"].append({"rank": i, "confidence": "offline match", "product": product})
            out["status"] = "candidate_set" if out["candidates"] else "no_candidates"

    out["seconds"] = round(time.time() - t0, 2)
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
        elif url.path == "/api/restrictions":
            self._send(200, json.dumps(RESTRICTIONS).encode(), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def log_message(self, fmt, *args):  # quieter console
        sys.stderr.write("  " + fmt % args + "\n")


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    print("Loading model table (about 8 s)...", flush=True)
    t = time.time(); _db(); print(f"Ready in {time.time()-t:.1f} s.", flush=True)
    if FEEDER_IMPORT_ERROR:
        print(f"Note: live feeder unavailable ({FEEDER_IMPORT_ERROR}). Offline mode.")
    print(f"Open http://localhost:{port}  (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
