# Team-13-BUS-517-Final-Project
AI tool that can identify whether a user can eat an item (based on dietary restriction) or whether its healthy for them to do so


## Machine-learning models (`ml/`)

Three trained models that fill gaps in Open Food Facts for 532,781 products sold in the US, UK, Canada, Australia, Ireland and New Zealand:

- **Food group** (38 groups): neural net, 97.4% correct when it answers.
- **Yuka health score** (0-100): neural net.
- **Diet and allergy flags**: LightGBM. Each product is safe, not safe or unknown for vegan, vegetarian, pescetarian, dairy, gluten, soy, egg, tree nut, peanut, sesame, fish and shellfish.

`ml/feeder_bridge.py` attaches these predictions to `food_db_adapter.py` results by barcode, and adds a `get_model_predictions` AI tool. Answers come from a local table in under a second, with no extra dependencies. See [ml/README.md](ml/README.md).

## Lucky Bite website and phone app (`demo_app.py`)

A local web page that runs the data feeder and the ML models end to end:

```bash
python3 -m pip install -r requirements.txt   # only `requests`
python3 demo_app.py                           # loads the product table (~10 s)
# website: http://localhost:8000    phone app: http://localhost:8000/app
# LB_PHONE=1 python3 demo_app.py  also serves the app to phones on the same Wi-Fi (it prints the address)
```

Type a product name, a barcode, or paste a store link (Target, Walmart, Whole Foods, Kroger, Amazon), and tick the user's restrictions. The page shows:

- the product, an "OK for you / Not for you / Check the label" verdict and a flag per restriction;
- the food group and health score (0-100, Yuka scale);
- up to 3 healthier swaps from the same subcategory that are safe for every restriction picked, each with links to find it at Target, Walmart and Whole Foods.

**Order of lookups**

1. **Databases first.** The barcode (from the link or the page) is looked up in Open Food Facts, then in our product table (532,781 products with precomputed model answers).
2. **Models second.** If neither has the product, the page reads the store page itself (product name, ingredient list, "Contains / May contain" line, nutrition panel converted to per 100 g) and the models predict the food group, health score and the 12 flags live (`ml/live_model.py`, plain Python, about 2 s). The card says when an answer was predicted this way; hover a flag to see why.

A product whose own name names an allergen (e.g. "Peanut Butter Spread") is never shown as safe for that allergen, even when its ingredient list in Open Food Facts is incomplete.

**Phone app** (`/app`, `demo/app.html`): the same backend in a phone layout: pick restrictions once, then scan a barcode (live camera on `localhost`/https, or a photo of the barcode elsewhere), search, or paste a store link. It can be added to the phone's home screen. On a laptop it shows inside a phone frame.
