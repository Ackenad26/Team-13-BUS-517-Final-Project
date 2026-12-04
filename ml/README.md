# Machine-learning models (Marc)

Three models that fill gaps in the product data, so the app can answer for (almost) any barcode:

| Model | Question it answers | Winner | Test cost (lower is better) | Coverage gained |
|---|---|---|---|---|
| Food group | "What kind of product is this?" (38 groups, e.g. *Cheese*, *Breakfast cereals*) | Neural net (1 hidden layer, 256 units) | $25.33 per 1,000 products; 97.4% correct when it answers | 98,547 of 231,370 products that had no group |
| Yuka score | "How healthy is it?" (0-100) | Neural net (1 hidden layer, 256 units) | $69 per 1,000 products ($95 when nutrients are missing) | 61,882 of 101,956 products that had no score |
| Diet & allergy flags | "Is it safe for me?" for 12 restrictions: vegan, vegetarian, pescetarian, dairy, gluten, soy, egg, tree nut, peanut, sesame, fish, shellfish | LightGBM | $6.76 per 1,000 checks | Every product gets safe / not safe / unknown |

Each model was compared against four others (logistic or ridge regression, decision tree, random forest, LightGBM or neural net) with 5-fold cross-validation **split by brand**, so a brand seen in training never appears in its test fold. Every model is allowed to answer **"unknown"** when a wrong answer would cost more than not answering; the cut-offs come from the business costs we agreed on (for example, wrongly calling a product allergy-safe costs $24, saying "check the label" costs $0.60).

## Data

* Source: Open Food Facts products sold in the US, UK, Canada, Australia, Ireland and New Zealand with an ingredient list, merged with Yuka scores: **532,781 products**.
* `data/product_predictions.csv.gz` (14 MB) holds the final answer for every product, one row per barcode:
  `code, product_name, brands, food_group, food_group_source, yuka_score, yuka_source`, the 12 restriction columns, `us` (1 = sold in the US) and `categories` (Open Food Facts category tags).
  `*_source` is `original` (came with the data), `model` (our prediction) or `unknown`.
* The raw merged dataset (`luckybite_merged.csv.gz`, 126 MB) and per-fold model outputs are too large for GitHub. They live in the project's shared folder; ask Marc for a copy if you need to retrain.

## Using it in the app

```python
from ml.product_lookup import ProductLookup

db = ProductLookup()                                 # load once at app start (~8 s)
db.lookup("0000111301263")                           # name, brand, food group, Yuka score, all 12 flags
db.check("0000111301263", ["vegan", "peanut"])       # {"vegan": "not safe", "peanut": "safe"}
db.alternatives("0000111301263", ["dairy"], n=3)     # 3 US products, same food group, safe for the user, higher Yuka score
```

After loading, each lookup takes well under a second (target was 15 seconds per product). Only the Python standard library is needed. Try it from the repo root with `python -m ml.product_lookup <barcode>`.

### With the data feeder (`food_db_adapter.py`)

`ml/feeder_bridge.py` connects the models to the feeder without changing it:

```python
from food_db_adapter import search_products_for_ai
from ml.feeder_bridge import add_model_predictions, get_model_predictions_tool, MODEL_PREDICTIONS_TOOL

result = search_products_for_ai("Nutella 750 g jar", hydrate_limit=3)
for cand in result["candidates"]:
    if cand.get("product"):
        add_model_predictions(cand["product"], ["vegan", "tree nuts"])   # adds product["model_predictions"]
```

Or register `MODEL_PREDICTIONS_TOOL` as a third AI tool next to `search_food_products` and `find_food_alternatives`, handled by `get_model_predictions_tool(barcode, restrictions)`. The AI calls it once it has picked a candidate's barcode. This is most useful when Open Food Facts has no ingredient list (the feeder then says "uncertain") or no Nutri-Score. Everyday words such as "milk", "peanuts" or "pescatarian" are mapped to the model's 12 restriction names. Barcodes outside the 532,781 covered products return `"status": "not_in_model_table"`, and the AI falls back to the feeder.

**The live label wins.** If the Open Food Facts record the feeder fetched declares an allergen, or says "may contain" it, `add_model_predictions` sets that restriction to "not safe" even when the model said "safe". It lists each such case under `label_overrides`.

**Recommendations** are given for every product, whether or not the user can eat it, so they always see a healthier option. The rule: up to 3 products in the **same subcategory**, that are **safe for every restriction the user chose**, with a **higher Yuka score**, and that Open Food Facts lists as **sold in the US**. They are ranked by Yuka score.

"Same subcategory" means the deepest level of the Open Food Facts category tree (`data/category_depth.json`) that the product has and that contains at least one substitute (for example, Nutella → `en:cocoa-and-hazelnuts-spreads`, Cheerios → `en:extruded-cereals`). If that level has only 1 or 2 substitutes, only those are returned. The list is never padded from broader levels. It falls back to the broad food group only when no category level has a substitute. Each alternative reports the category it matched on in `matched_on`.

How to show the answers:

* **food_group = "unknown"**: hide the category and skip alternatives.
* **yuka_score = None**: say the score isn't available yet.
* **restriction = "unknown"**: show "Check the label" rather than safe or not safe.

## Retraining

`training/` has the scripts behind each model, plus the cross-validation results:

* `training/category/`: food-group classifier (`prep.py` → `run.py` per model and fold → `final_fill.py`); per-group accuracy in `mlp_per_class.csv`.
* `training/yuka/`: Yuka score regression (`prep.py`, `makefolds.py`, `run.py`, `tune.py`, `final_fill.py`); results in `results_summary.json`.
* `training/diet/`: diet and allergy flags (`prep.py` builds labels, `train.py` / `run.py` cross-validate, `fill.py` predicts, `match.py` and `post.py` apply the ingredient-matching and evidence rules); results in `cv_results_all_models.csv`.

They need `pandas`, `numpy`, `scikit-learn`, `lightgbm` and the raw merged dataset, and expect it in a `data/` folder next to them. Some paths in the scripts point to the original working folders and may need adjusting.

## Live predictions for products in no database (`ml/live_model.py`)

When a product is in neither Open Food Facts nor our table, the demo page predicts from what the store page shows. The three models were retrained on exactly those inputs (product name, ingredient list, nutrition panel, allergen line), with the same brand-grouped folds and the same business costs. Scripts and results: `ml/training/live/`.

| Model | Store-page version | Test cost per 1,000 | Earlier model (full Open Food Facts record) |
|---|---|---|---|
| Food group | Neural net, 256 units | $24.62 ($28.63 without a nutrition panel); 97.7% correct when it answers | $25.33 |
| Health score | Neural net, 256 units, "unknown" by bucket | $109 ($145 without a nutrition panel: mostly "not sure") | $69 / $95 (used Nutri-Score and NOVA, which store pages don't have) |
| Diet & allergy | Ingredient rules, then LightGBM with cost-tuned cut-offs | $6 to $68 with a "Contains / May contain" line, $20 to $130 without one (stricter cut-offs, more "check the label"); per restriction in `ml/training/live/diet_eval*.json` | $2 to $21 |

* Rules come first: an allergen named in the ingredients or in the "Contains / May contain" line makes that restriction "not safe"; Marc's rules ("vegan" in the name, fish oil) apply as before. Without an ingredient list, everything the rules can't settle is "check the label".
* The models are stored as plain numbers (`ml/data/live/`, 13 MB) and run in pure Python: no installs. `ml/training/live/parity.py` and `export_verify.py` check that the pure-Python version gives the same numbers as scikit-learn / LightGBM.
* Swaps for a predicted product use the subcategory most of its closest products in the table share.
* Vegan rule (Marc, 2026-12-04): a full English ingredient list with no animal ingredient makes a product vegan, vegetarian and pescetarian, even when Open Food Facts only says "maybe vegan" (natural flavors, sugar), e.g. Oreo. "May contain milk" still makes it not dairy-free but doesn't change the diet. The rule is skipped when the product name names an animal product (e.g. "sliced bacon" with an incomplete list). It was applied to the product table too: 167,308 products became vegan-safe (151,727 were "check the label" before).
