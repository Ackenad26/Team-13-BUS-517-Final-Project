# Team-13-BUS-517-Final-Project
AI tool that can identify whether a user can eat an item (based on dietary restriction) or whether its healthy for them to do so


## Machine-learning models (`ml/`)

Three trained models that fill gaps in Open Food Facts for 532,781 products sold in the US, UK, Canada, Australia, Ireland and New Zealand:

- **Food group** (38 groups): neural net, 97.4% correct when it answers.
- **Yuka health score** (0-100): neural net.
- **Diet and allergy flags**: LightGBM. Each product is safe, not safe or unknown for vegan, vegetarian, pescetarian, dairy, gluten, soy, egg, tree nut, peanut, sesame, fish and shellfish.

`ml/feeder_bridge.py` attaches these predictions to `food_db_adapter.py` results by barcode, and adds a `get_model_predictions` AI tool. Answers come from a local table in under a second, with no extra dependencies. See [ml/README.md](ml/README.md).
