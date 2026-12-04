"""Live predictions for products that are in no database, from what a store page shows:
product name, ingredient list, allergen warning and (if given) the nutrition panel.

Pure Python (standard library only): the trained models are stored as plain numbers in
ml/data/live/ and evaluated here, so nothing needs installing.

    from ml.live_model import LiveModels
    lm = LiveModels()                      # ~2 s, once
    lm.predict(name="Siete Sour Cream and Onion Kettle Chips", ingredients="Potatoes, Avocado Oil, ...",
               warning="Contains: Milk", nutrients={"energy-kcal_100g": 500, "fat_100g": 25, ...})

Models (retrained for store pages; see training/live/):
  * food group: neural net, 1 hidden layer of 256 (int8 weights), answers only above its confidence cut-off
  * Yuka score: neural net, 1 hidden layer of 256, says "unknown" where the expected cost is above $0.15
  * diet & allergy flags: ingredient rules first, then LightGBM trees with cost-tuned cut-offs
"""
from __future__ import annotations

import gzip
import json
import math
import os
import re
from array import array
from collections import Counter

from . import live_rules as R

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE_DIR = os.path.join(HERE, "data", "live")


def _load_json(path):
    with gzip.open(path + ".json.gz", "rt", encoding="utf8") as f:
        return json.load(f)


class _Featurizer:
    """Same features as training (training/live/feat.py), rebuilt in pure Python."""

    def __init__(self, fe: dict):
        self.nv, self.ni = fe["name_vocab"], fe["ing_vocab"]
        self.nidf, self.iidf = fe["name_idf"], fe["ing_idf"]
        self.hints = [re.compile(a) for a, _ in fe["hints"]]
        self.nut, self.caps = fe["nut"], fe["caps"]
        self.med, self.mu, self.sd = fe["med"], fe["mu"], fe["sd"]
        self.tok = re.compile(r"(?u)\b[a-z][a-z]+\b")
        self.n_name, self.n_ing = len(self.nidf), len(self.iidf)
        self.n_base = self.n_name + self.n_ing + len(self.hints) + 2 * len(self.nut)

    def _tfidf(self, text, vocab, idf, offset, out):
        words = self.tok.findall(text)
        grams = words + [words[i] + " " + words[i + 1] for i in range(len(words) - 1)]
        cnt = Counter(g for g in grams if g in vocab)
        vals = {vocab[g]: (1.0 + math.log(c)) * idf[vocab[g]] for g, c in cnt.items()}
        norm = math.sqrt(sum(v * v for v in vals.values())) or 1.0
        for j, v in vals.items():
            out[offset + j] = v / norm

    def transform(self, name: str, ingredients: str, nutrients: dict | None) -> dict[int, float]:
        name, ing = (name or "").lower(), (ingredients or "").lower()
        x: dict[int, float] = {}
        self._tfidf(name, self.nv, self.nidf, 0, x)
        self._tfidf(ing, self.ni, self.iidf, self.n_name, x)
        o = self.n_name + self.n_ing
        s = ing + " " + name
        for j, r in enumerate(self.hints):
            if r.search(s):
                x[o + j] = 1.0
        o += len(self.hints)
        k = len(self.nut)
        for j, c in enumerate(self.nut):
            v = (nutrients or {}).get(c)
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = None
            if v is None or v != v or v < 0 or v > self.caps.get(c, 100):
                lv, miss = self.med[j], 1.0
            else:
                lv, miss = math.log1p(v), 0.0
            z = (lv - self.mu[j]) / self.sd[j]
            if z:
                x[o + j] = z
            if miss:
                x[o + k + j] = 1.0
        return x


class _MLP:
    """1 hidden layer (ReLU), int8 first-layer weights with one scale per hidden unit."""

    def __init__(self, path: str):
        self.meta = m = _load_json(path)
        self.n_in, self.n_h = m["n_in"], m["n_hidden"]
        with gzip.open(path + ".bin.gz", "rb") as f:
            self.W1 = array("b", f.read())
        assert len(self.W1) == self.n_in * self.n_h
        self.s1, self.b1, self.W2, self.b2 = m["s1"], m["b1"], m["W2"], m["b2"]
        self.feat = _Featurizer(m["feat"])

    def forward(self, x: dict[int, float]) -> list[float]:
        H = self.n_h
        acc = [0.0] * H
        W1 = self.W1
        for i, v in x.items():
            row = W1[i * H:(i + 1) * H]
            for j in range(H):
                acc[j] += v * row[j]
        h = [max(0.0, a * s + b) for a, s, b in zip(acc, self.s1, self.b1)]
        nz = [(j, hj) for j, hj in enumerate(h) if hj]
        return [b + sum(hj * self.W2[j][k] for j, hj in nz) for k, b in enumerate(self.b2)]


def _pct(p):
    return "over 99%" if p >= 0.99 else f"{p:.0%}"


def _tree(node, x):
    while isinstance(node, list):
        feat, thr, default_left, missing, left, right = node
        v = x.get(feat, 0.0)
        if (missing == "Zero" and v == 0.0) or (missing == "NaN" and v != v):
            node = left if default_left else right
        else:
            node = left if v <= thr else right
    return node


class LiveModels:
    def __init__(self, folder: str = LIVE_DIR):
        self.cat = _MLP(os.path.join(folder, "cat_model"))
        self.yuka = _MLP(os.path.join(folder, "yuka_model"))
        self.diet = _load_json(os.path.join(folder, "diet_model"))
        self.diet_feat = _Featurizer(self.diet["feat"])
        self.groups = self.yuka.meta["groups"]

    # ---- food group
    def food_group(self, name, ingredients, nutrients):
        z = self.cat.forward(self.cat.feat.transform(name, ingredients, nutrients))
        mx = max(z)
        e = [math.exp(v - mx) for v in z]
        p = [v / sum(e) for v in e]
        k = max(range(len(p)), key=p.__getitem__)
        cls = self.cat.meta["classes"][k]
        if p[k] >= self.cat.meta["threshold"]:
            return cls, p[k]
        return "unknown", p[k]

    # ---- Yuka score
    def yuka_score(self, name, ingredients, nutrients, group):
        f = self.yuka.feat
        x = f.transform(name, ingredients, nutrients)
        gi = self.groups.index(group) if group in self.groups else len(self.groups)
        x[f.n_base + gi] = 1.0
        q = min(100.0, max(0.0, 100.0 * self.yuka.forward(x)[0]))
        missing = sum(1 for c in f.nut if (nutrients or {}).get(c) is None)
        band = 0 if q < 25 else 1 if q < 50 else 2 if q < 75 else 3
        bucket = min(missing, 8) // 4 * 4 + band
        ok = self.yuka.meta["answer_by_bucket"].get(str(bucket), False)
        return (int(round(q)) if ok else None), int(round(q)), missing

    # ---- diet & allergy flags
    def flags(self, name, ingredients, warning):
        """safe / not safe / unknown for the 12 restrictions, with the reason for each."""
        ing = R.clean(ingredients)
        warn = (warning or "").lower()
        out = {}
        in_ing = set(R.allergen_hits(ing))
        in_warn = set(R.allergen_hits(warn))
        forced = {}
        for k in in_ing | in_warn:
            forced[k] = (0, "in the ingredient list" if k in in_ing else f"allergen warning: {warning.strip()[:80]}")
        for k in in_ing:        # diets follow what is IN the product, not "may contain" warnings
            for dt in R.ALLERGEN_DIETS.get(k, []):
                forced.setdefault(dt, (0, f"contains {k.replace('_', ' ')}"))
        name_rules = R.name_diet_rules(name)
        for k, (v, why, strong) in name_rules.items():
            if strong:
                forced[k] = (v, why)
        for k, v in R.diet_from_ingredients(name, ingredients).items():
            forced.setdefault(k, (v, "no animal ingredient in the ingredient list"))
        for k, (v, why, strong) in name_rules.items():
            if not strong and not (k in R.ALLERGEN_DIETS.get('dairy', []) and 'dairy' in in_ing) \
                    and not (k in R.ALLERGEN_DIETS.get('egg', []) and 'egg' in in_ing):
                forced.setdefault(k, (v, why))
        for k, v in R.hard_rules(name, ing).items():
            forced[k] = (v, "'vegan' in the product name" if v else "contains fish oil")
        if not ing.strip():     # no ingredient list: only what the warning / name rules say
            for t in R.T:
                v = forced.get(t)
                out[t] = ({0: "not safe", 1: "safe"}[v[0]], v[1]) if v else ("unknown", "no ingredient list on the page")
            return out
        x = self.diet_feat.transform(name, ingredients, None)
        f32 = array("f", x.values())        # trees were trained on float32 features
        x = dict(zip(x.keys(), f32))
        anim = R.animal_words(name or "", ing)
        for t in R.T:
            if t in forced:
                out[t] = ({0: "not safe", 1: "safe"}[forced[t][0]], forced[t][1])
                continue
            m = self.diet["targets"][t]
            raw = sum(_tree(tr, x) for tr in m["trees"])
            p = 1.0 / (1.0 + math.exp(-raw))
            # without a "Contains / May contain" line the model must also cover what such a line would say,
            # so it uses stricter cut-offs, tuned for that case
            ts, tn = (m["t_safe"], m["t_notsafe"]) if warn.strip() else (m.get("t_safe_nw", m["t_safe"]), m.get("t_notsafe_nw", m["t_notsafe"]))
            if p >= ts:
                out[t] = ("safe", f"model ({_pct(p)} sure it is safe)")
            elif p <= tn and (t not in anim or anim[t]):
                out[t] = ("not safe", f"model ({_pct(1 - p)} sure it is not safe)")
            else:
                out[t] = ("unknown", "model not sure enough: check the label")
        return out

    def predict(self, name: str = "", ingredients: str = "", warning: str = "", nutrients: dict | None = None,
                restrictions: list[str] | None = None) -> dict:
        nutrients = {k: v for k, v in (nutrients or {}).items() if v is not None}
        group, conf = self.food_group(name, ingredients, nutrients)
        score, raw, missing = self.yuka_score(name, ingredients, nutrients, group)
        fl = self.flags(name, ingredients, warning)
        wanted = restrictions or R.T
        return {
            "status": "ok",
            "source": "Live prediction from the store page (Team 13 models retrained for store pages)",
            "food_group": group,
            "food_group_source": "model" if group != "unknown" else "unknown",
            "food_group_confidence": round(conf, 3),
            "yuka_score": score,
            "yuka_source": "model" if score is not None else "unknown",
            "yuka_estimate_if_unsure": raw,
            "nutrients_missing": missing,
            "restriction_flags": {t: fl[t][0] for t in wanted},
            "restriction_reasons": {t: fl[t][1] for t in wanted},
        }
