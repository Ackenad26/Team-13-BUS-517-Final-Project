# AI Training Data Builder

`training_data_builder.py` uses the existing Open Food Facts feeder to create
reviewable AI tool-use examples. It prepares training data; it does not train a
model by itself.

Install the project dependency first:

```bash
python3 -m pip install -r requirements.txt
```

## What the dataset teaches

Use these examples to teach an AI how to:

- turn a user's product description into structured search arguments;
- create a complete dietary restriction profile;
- call `search_food_products`;
- interpret confidence, ambiguity, and missing data;
- call `find_food_alternatives` with a specific product type and health goal;
- explain evidence without inventing product facts.

Do not use the dataset to make the model memorize ingredients or nutrition.
Those facts should continue to come from the live data feeder.

## Files

- `training_data_builder.py` — validates, collects, and exports JSONL records.
- `training_scenarios.example.jsonl` — three editable example scenarios.
- `food_db_adapter.py` — runtime data source used during collection.

## Step 1: Create scenarios

Copy the example file and edit it:

```bash
cp training_scenarios.example.jsonl training_scenarios.jsonl
```

Each JSONL line represents one scenario. Required fields are:

```json
{
  "scenario_id": "unique_name",
  "user_message": "What the user says to the AI",
  "product_query": "The product description passed to the feeder"
}
```

Useful optional fields are `search_hints`, `restriction_profile`,
`user_profile`, `alternative_request`, `system_instruction`,
`expected_response`, `review_status`, and `review_notes`.

The AI team or a human author must decide the intended tool arguments. The
builder does not invent dietary restrictions or correct answers.

## Step 2: Validate scenarios

```bash
python3 training_data_builder.py validate-scenarios \
  --input training_scenarios.jsonl
```

Fix every invalid line before collecting data.

## Step 3: Collect live tool results

```bash
python3 training_data_builder.py collect \
  --input training_scenarios.jsonl \
  --output collected_training_examples.jsonl
```

The builder records the user message, exact tool calls and arguments, product
candidates and evidence, optional alternatives, collection time, and source
metadata.

The default one-second delay between scenarios reduces API pressure. Increase
it with `--delay-seconds` for a larger class dataset. The program refuses to
overwrite output unless `--overwrite` is explicitly supplied.

## Step 4: Human review

Open `collected_training_examples.jsonl`. For each usable record:

1. Confirm the product candidate matches the user's request.
2. Confirm restriction evidence and uncertainty are correct.
3. Confirm alternatives are relevant.
4. Write a clear `expected_response`.
5. Change `review_status` to `approved`.
6. Add review notes when anything is uncertain.

Set incorrect or unusable records to `rejected`. Never approve an example only
because collection completed successfully; Open Food Facts may be incomplete.

## Step 5: Validate reviewed records

```bash
python3 training_data_builder.py validate-records \
  --input collected_training_examples.jsonl
```

## Step 6: Export approved examples

```bash
python3 training_data_builder.py export \
  --input collected_training_examples.jsonl \
  --output approved_training_dataset.jsonl
```

Only records marked `approved` with a non-empty `expected_response` are
exported. Draft, rejected, incomplete, and errored records are skipped.

## Export format

The export is model-neutral JSONL. Each line contains a user message, assistant
tool call, tool result, and human-approved assistant response:

```json
{
  "schema_version": "1.0",
  "scenario_id": "example_id",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "tool_call": {"name": "...", "arguments": {}}},
    {"role": "tool", "name": "...", "content": {}},
    {"role": "assistant", "content": "Human-approved response"}
  ],
  "metadata": {
    "product_data_source": "Open Food Facts",
    "human_reviewed": true
  }
}
```

The AI team can convert this model-neutral structure into the format required
by its training framework.

## Important rules

- Keep training, validation, and final evaluation scenarios separate.
- Do not approve low-confidence product matches.
- Do not treat missing ingredients as proof that a product is safe.
- Do not put API keys, private user data, or personal information in JSONL.
- Preserve scenario ID, collection time, source, and review status.
- Recollect examples when the feeder contract changes substantially.
- Continue using the live feeder after training so product facts stay current.
