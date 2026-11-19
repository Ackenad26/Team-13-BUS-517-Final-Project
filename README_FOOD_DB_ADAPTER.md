FOOD DB ADAPTER — TEAM GUIDE
=============================

What this program does
----------------------

food_db_adapter.py is a data tool for the team's AI.

The website user only types a product name. The feeder then:

1. Searches Open Food Facts by product name.
2. Returns ranked product candidates with confidence and match evidence.
3. Retrieves ingredients, allergens, package size, nutrition, Nutri-Score,
   NOVA group, and an image for the strongest candidates.
4. Checks restrictions supplied by the AI.
5. Finds relevant alternatives using goals and product-type hints supplied by
   the AI.

The feeder does not call an AI model and does not make the final decision.
The AI interprets the user, selects a supported candidate, and explains the
result.


Setup
-----

Python 3.9 or newer is recommended.

Install the only external dependency:

    python3 -m pip install -r requirements.txt

Open Food Facts read requests do not require an API key. Internet access is
required when running the feeder.


Main function for the AI team
-----------------------------

Use search_products_for_ai. The website user does not need a barcode.

    from food_db_adapter import search_products_for_ai

    result = search_products_for_ai(
        product_query="Nutella 750 g jar",
        limit=5,
        hydrate_limit=3,
    )

result is a normal Python dictionary and can be sent directly to the AI as
structured JSON.


How to connect the feeder to the AI
------------------------------------

Run food_db_adapter.py in the backend. Do not copy the whole Python file into
the model prompt. Expose small backend functions as tools that the AI can call.

Recommended search tool wrapper:

    from food_db_adapter import search_products_for_ai

    def search_food_products_tool(
        product_query,
        search_hints=None,
        restriction_profile=None,
    ):
        return search_products_for_ai(
            product_query=product_query,
            search_hints=search_hints,
            restriction_profile=restriction_profile,
            limit=5,
            hydrate_limit=3,
        )

Register that function with the team's AI framework using a tool definition
similar to this. The exact wrapper syntax will depend on the model SDK:

    SEARCH_FOOD_TOOL = {
        "name": "search_food_products",
        "description": (
            "Search Open Food Facts by a user-entered product name and return "
            "ranked candidates, ingredients, allergens, nutrition, health "
            "scores, package evidence, and restriction checks."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "product_query": {
                    "type": "string",
                    "description": "Product name or listing typed by the user",
                },
                "search_hints": {
                    "type": ["object", "null"],
                    "description": (
                        "Optional AI-inferred product_name, brand, package_size, "
                        "pack_count, and container_type"
                    ),
                },
                "restriction_profile": {
                    "type": ["object", "null"],
                    "description": (
                        "AI-created avoid_ingredients, ingredient_aliases, and "
                        "exclude_traces"
                    ),
                },
            },
            "required": ["product_query"],
        },
    }

When the model requests this tool, the backend should:

1. Read the tool arguments produced by the AI.
2. Call search_food_products_tool with those arguments.
3. Serialize the returned dictionary as JSON.
4. Send that JSON back to the model as the tool result.
5. Let the model inspect status, confidence, evidence, and restriction_check.
6. Let the model answer the user or ask one short clarifying question.

The AI should follow this decision flow:

    User names a product
        -> AI creates optional search hints and restrictions
        -> AI calls search_food_products
        -> feeder returns candidates
        -> AI checks status and evidence
        -> AI selects a supported candidate OR asks for clarification
        -> AI explains the product facts and restrictions


Alternative tool wrapper
------------------------

The user still never enters a barcode. After selecting a candidate, the AI can
use that candidate's barcode internally to request alternatives:

    from food_db_adapter import get_product_for_ai, find_alternative_candidates

    def find_food_alternatives_tool(
        selected_barcode,
        restriction_profile=None,
        alternative_goal=None,
        alternative_search_hints=None,
    ):
        selected_product = get_product_for_ai(
            selected_barcode,
            restriction_profile=restriction_profile,
        )
        return find_alternative_candidates(
            selected_product,
            restriction_profile=restriction_profile,
            limit=3,
            alternative_goal=alternative_goal,
            alternative_search_hints=alternative_search_hints,
        )

Register this wrapper as a second AI tool named find_food_alternatives. Require:

    selected_barcode
        Internal barcode from the candidate chosen by the AI.

    alternative_search_hints
        Product type, included terms, excluded terms, and a specific category.

Optional arguments are restriction_profile and alternative_goal.

The AI must not call the alternative tool until it has selected a sufficiently
supported product candidate. It should recommend from compatible_candidates or
preference_matched_candidates, never from unverified_candidates without a clear
warning.


Optional search hints from the AI
---------------------------------

The AI can turn its understanding of the user's words into structured hints:

    result = search_products_for_ai(
        product_query="Coke 12 pack",
        search_hints={
            "product_name": "Coca-Cola",
            "brand": "Coca-Cola",
            "package_size": "12 fl oz",
            "pack_count": 12,
            "container_type": "can",
        },
        limit=5,
        hydrate_limit=3,
    )

These hints come from the AI or webpage context. The user should not be forced
to complete separate brand, size, or barcode fields.


How the AI should handle search results
---------------------------------------

Check result["status"] before choosing a product:

    candidate_set
        A leading candidate exists. The AI must still check its evidence.

    ambiguous
        Multiple candidates are close. Compare them or ask the user one short
        clarifying question.

    low_confidence
        Do not assume a match. Ask for a clearer name, brand, or size.

    no_candidates
        No usable Open Food Facts records were found.

Each item in result["candidates"] contains:

    rank
    match_score
    confidence
    match_evidence
    retrieval_status
    product

For hydrated candidates, candidate["product"] contains the complete product
facts. Do not automatically trust candidates[0] without checking status,
confidence, package evidence, and the score difference between candidates.


Dietary restrictions
--------------------

The AI creates the complete restriction profile. The feeder only checks the
terms and aliases it receives.

Example for a user who cannot eat pork:

    restriction_profile = {
        "avoid_ingredients": [
            "pork",
            "gelatin",
            "gelatine",
            "bacon",
            "ham",
            "lard",
        ],
        "ingredient_aliases": {
            "pork": ["porcine"],
        },
        "exclude_traces": True,
    }

    result = search_products_for_ai(
        product_query="Haribo Goldbears 5 oz bag",
        search_hints={"brand": "Haribo"},
        restriction_profile=restriction_profile,
    )

A hydrated product may contain:

    product["restriction_check"]["status"]

Possible restriction statuses:

    compatible
    incompatible
    uncertain
    not_checked

Missing ingredient data produces uncertain, not compatible. The AI should use
the exact evidence in restriction_check["matches"] when explaining a conflict.


Health information
------------------

Each hydrated product can include:

    product["nutrition_per_100g"]
    product["scores"]["nutriscore_grade"]
    product["scores"]["nova_group"]

Nutrition fields include calories, fat, saturated fat, carbohydrates, sugar,
fiber, protein, salt, and sodium. Values may be null when Open Food Facts does
not have the information.

The AI must not treat a missing value as zero.


Finding alternatives
--------------------

After the AI selects a supported product candidate, it can ask the feeder for
alternatives:

    from food_db_adapter import find_alternative_candidates

    selected_product = result["candidates"][0]["product"]

    alternatives = find_alternative_candidates(
        selected_product,
        restriction_profile=restriction_profile,
        limit=3,
        alternative_goal={
            "nutrient": "sugar",
            "direction": "less",
        },
        alternative_search_hints={
            "product_type": "cola",
            "include_terms": ["cola", "coca-cola", "pepsi"],
            "exclude_terms": ["yogurt", "milk", "juice", "energy drink"],
            "category_tags": ["en:colas"],
        },
    )

The AI must supply alternative_search_hints. Without them, the feeder returns
needs_search_hints instead of suggesting unrelated products.

Supported goals include more or less:

    calories
    fat
    saturated_fat
    carbohydrates
    sugar
    fiber (or fibre)
    protein
    salt
    sodium

Important alternative result lists:

    preference_matched_candidates
        Compatible products that meet the requested nutrition goal.

    compatible_candidates
        Products that did not match the supplied restrictions.

    unverified_candidates
        Products missing enough ingredient information to verify safety.

The AI makes the final recommendation and explains tradeoffs. A product with
less sugar is not automatically healthier in every way.


Recommended AI behavior
-----------------------

Give the model instructions similar to these:

    Use only the supplied product data and user profile.
    Do not invent ingredients, nutrition values, allergens, or package details.
    Check the candidate-set status and evidence before selecting a product.
    If identification is ambiguous or low-confidence, ask one short question.
    Treat missing information as uncertain, not safe.
    Enforce the user's restriction profile before suggesting alternatives.
    Recommend only semantically eligible alternatives.
    Explain relevant Nutri-Score, NOVA, and nutrient tradeoffs.
    Advise users with severe allergies to verify the physical package label.


Simple backend example
----------------------

    from food_db_adapter import FoodDatabaseError, search_products_for_ai

    def build_ai_input(product_query, user_profile, restriction_profile=None):
        try:
            search_result = search_products_for_ai(
                product_query=product_query,
                restriction_profile=restriction_profile,
            )
        except (FoodDatabaseError, ValueError) as error:
            return {
                "status": "data_feeder_error",
                "message": str(error),
            }

        return {
            "user_profile": user_profile,
            "product_search": search_result,
        }


Manual demo tests
-----------------

Product-name search:

    python3 food_db_adapter.py \
        --query "Coca-Cola 12 pack cans" \
        --brand "Coca-Cola" \
        --ai-candidates \
        --hydrate 3

Restriction and alternative search:

    python3 food_db_adapter.py \
        --query "Haribo Goldbears 5 oz bag" \
        --brand "Haribo" \
        --avoid "pork" \
        --avoid "gelatin" \
        --avoid "gelatine" \
        --alternatives 3 \
        --alternative-type "gummy candy" \
        --alternative-include "gummy" \
        --alternative-category "en:gummy-candies"

The command prints the same JSON-compatible data that can be passed to the AI.


Source and safety note
----------------------

Product facts come from Open Food Facts. Its records are community-maintained
and may be incomplete, outdated, or associated with a different package size.
Keep the source attribution in the website and project documentation.

This feeder is appropriate for the team's class demonstration. It is not a
medical diagnosis tool. Users with severe allergies should always verify the
physical product label.


Training-data builder
---------------------

To create reviewed examples for training or evaluating the AI, use:

    training_data_builder.py
    training_scenarios.example.jsonl
    README_TRAINING_DATA.md

The training builder reuses this feeder and preserves the tool calls and tool
results. It does not replace the live product-data integration. Follow
README_TRAINING_DATA.md for the validation, collection, review, and export
workflow.
