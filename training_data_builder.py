"""Build reviewed AI-training examples from the Open Food Facts data feeder.

This program does not train a model. It turns human-authored scenarios into
reproducible tool-call records that an AI team can review and export as JSONL.

Typical workflow:

    python3 training_data_builder.py validate-scenarios \
        --input training_scenarios.example.jsonl

    python3 training_data_builder.py collect \
        --input training_scenarios.example.jsonl \
        --output collected_training_examples.jsonl

    # Human reviews each record, writes expected_response, and changes
    # review_status to "approved".

    python3 training_data_builder.py export \
        --input collected_training_examples.jsonl \
        --output approved_training_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from food_db_adapter import (
    FoodDatabaseError,
    find_alternative_candidates,
    search_products_for_ai,
)


SCHEMA_VERSION = "1.0"
REVIEW_STATUSES = {"draft", "needs_human_review", "approved", "rejected"}


class TrainingDataError(RuntimeError):
    """A scenario or training record is invalid."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty JSON objects from a JSONL file."""
    records: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise TrainingDataError(f"Could not read {path}: {exc}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TrainingDataError(
                f"{path}:{line_number} contains invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(value, dict):
            raise TrainingDataError(
                f"{path}:{line_number} must contain one JSON object"
            )
        value["_input_line"] = line_number
        records.append(value)
    return records


def write_jsonl(
    path: Path, records: Iterable[dict[str, Any]], overwrite: bool = False
) -> int:
    """Write JSONL without silently replacing an existing dataset."""
    if path.exists() and not overwrite:
        raise TrainingDataError(
            f"{path} already exists; use --overwrite only if replacement is intended"
        )
    serialized = []
    for record in records:
        clean_record = {key: value for key, value in record.items() if key != "_input_line"}
        serialized.append(json.dumps(clean_record, ensure_ascii=False, sort_keys=True))
    try:
        path.write_text(
            "\n".join(serialized) + ("\n" if serialized else ""),
            encoding="utf-8",
        )
    except OSError as exc:
        raise TrainingDataError(f"Could not write {path}: {exc}") from exc
    return len(serialized)


def validate_scenario(scenario: dict[str, Any]) -> list[str]:
    """Return validation errors for one human-authored input scenario."""
    errors: list[str] = []
    for field in ("scenario_id", "user_message", "product_query"):
        if not str(scenario.get(field) or "").strip():
            errors.append(f"{field} is required")

    for field in ("search_hints", "restriction_profile", "user_profile"):
        value = scenario.get(field)
        if value is not None and not isinstance(value, dict):
            errors.append(f"{field} must be an object when supplied")

    expected_response = scenario.get("expected_response")
    if expected_response is not None and not isinstance(expected_response, str):
        errors.append("expected_response must be a string or null")

    review_status = scenario.get("review_status", "draft")
    if review_status not in REVIEW_STATUSES:
        errors.append(
            "review_status must be draft, needs_human_review, approved, or rejected"
        )

    alternative = scenario.get("alternative_request")
    if alternative is not None:
        if not isinstance(alternative, dict):
            errors.append("alternative_request must be an object")
        else:
            rank = alternative.get("selected_candidate_rank", 1)
            if not isinstance(rank, int) or rank < 1:
                errors.append("alternative_request.selected_candidate_rank must be >= 1")
            for field in ("alternative_goal", "alternative_search_hints"):
                value = alternative.get(field)
                if value is not None and not isinstance(value, dict):
                    errors.append(f"alternative_request.{field} must be an object")
            if not isinstance(alternative.get("alternative_search_hints"), dict):
                errors.append(
                    "alternative_request.alternative_search_hints is required"
                )
    return errors


def _tool_call(name: str, arguments: dict[str, Any], result: Any) -> dict[str, Any]:
    return {
        "name": name,
        "arguments": arguments,
        "result": result,
    }


def collect_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """Call the runtime feeder and capture a reviewable tool interaction."""
    errors = validate_scenario(scenario)
    if errors:
        raise TrainingDataError("; ".join(errors))

    search_arguments = {
        "product_query": scenario["product_query"],
        "search_hints": scenario.get("search_hints"),
        "restriction_profile": scenario.get("restriction_profile"),
        "limit": int(scenario.get("candidate_limit", 5)),
        "hydrate_limit": int(scenario.get("hydrate_limit", 3)),
    }
    search_result = search_products_for_ai(**search_arguments)
    tool_calls = [_tool_call("search_food_products", search_arguments, search_result)]

    alternative = scenario.get("alternative_request")
    if alternative:
        selected_rank = alternative.get("selected_candidate_rank", 1)
        candidates = search_result.get("candidates") or []
        if selected_rank > len(candidates):
            raise TrainingDataError(
                f"selected_candidate_rank {selected_rank} exceeds returned candidates"
            )
        selected = candidates[selected_rank - 1]
        selected_product = selected.get("product")
        if not isinstance(selected_product, dict):
            raise TrainingDataError(
                "Selected candidate was not hydrated; increase hydrate_limit or choose "
                "a hydrated candidate"
            )
        alternative_arguments = {
            "selected_barcode": selected_product.get("barcode"),
            "restriction_profile": scenario.get("restriction_profile"),
            "limit": int(alternative.get("limit", 3)),
            "alternative_goal": alternative.get("alternative_goal"),
            "alternative_search_hints": alternative["alternative_search_hints"],
        }
        alternative_result = find_alternative_candidates(
            selected_product,
            restriction_profile=alternative_arguments["restriction_profile"],
            limit=alternative_arguments["limit"],
            alternative_goal=alternative_arguments["alternative_goal"],
            alternative_search_hints=alternative_arguments[
                "alternative_search_hints"
            ],
        )
        tool_calls.append(
            _tool_call(
                "find_food_alternatives",
                alternative_arguments,
                alternative_result,
            )
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "scenario_id": scenario["scenario_id"],
        "collection_status": "completed",
        "collected_at": _utc_now(),
        "user_message": scenario["user_message"],
        "system_instruction": scenario.get("system_instruction"),
        "user_profile": scenario.get("user_profile") or {},
        "tool_calls": tool_calls,
        "expected_response": scenario.get("expected_response"),
        "review_status": scenario.get("review_status", "needs_human_review"),
        "review_notes": scenario.get("review_notes"),
        "metadata": {
            "product_data_source": "Open Food Facts",
            "facts_are_snapshot_not_labels": True,
            "requires_human_review": True,
        },
    }


def collect_file(
    input_path: Path,
    output_path: Path,
    overwrite: bool = False,
    delay_seconds: float = 0.0,
    fail_fast: bool = False,
) -> tuple[int, int]:
    scenarios = read_jsonl(input_path)
    ids: set[str] = set()
    output_records: list[dict[str, Any]] = []
    completed = 0
    failed = 0

    for index, scenario in enumerate(scenarios):
        scenario_id = str(scenario.get("scenario_id") or "").strip()
        if scenario_id and scenario_id in ids:
            error = f"Duplicate scenario_id: {scenario_id}"
            if fail_fast:
                raise TrainingDataError(error)
            output_records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "scenario_id": scenario_id or None,
                    "collection_status": "error",
                    "collected_at": _utc_now(),
                    "error": error,
                    "review_status": "rejected",
                }
            )
            failed += 1
            continue
        if scenario_id:
            ids.add(scenario_id)

        try:
            output_records.append(collect_scenario(scenario))
            completed += 1
        except (TrainingDataError, FoodDatabaseError, ValueError) as exc:
            if fail_fast:
                raise
            output_records.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "scenario_id": scenario_id or None,
                    "collection_status": "error",
                    "collected_at": _utc_now(),
                    "user_message": scenario.get("user_message"),
                    "error": f"{type(exc).__name__}: {exc}",
                    "review_status": "rejected",
                }
            )
            failed += 1

        if delay_seconds > 0 and index < len(scenarios) - 1:
            time.sleep(delay_seconds)

    write_jsonl(output_path, output_records, overwrite=overwrite)
    return completed, failed


def validate_collected_record(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if record.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version must be {SCHEMA_VERSION}")
    if record.get("collection_status") != "completed":
        errors.append("collection_status must be completed")
    if not str(record.get("scenario_id") or "").strip():
        errors.append("scenario_id is required")
    if not str(record.get("user_message") or "").strip():
        errors.append("user_message is required")
    if not isinstance(record.get("tool_calls"), list) or not record.get("tool_calls"):
        errors.append("tool_calls must contain at least one call")
    if record.get("review_status") not in REVIEW_STATUSES:
        errors.append("review_status is invalid")
    return errors


def export_record(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one approved record to a model-neutral message sequence."""
    errors = validate_collected_record(record)
    if errors:
        raise TrainingDataError("; ".join(errors))
    if record.get("review_status") != "approved":
        raise TrainingDataError("record is not approved")
    expected_response = str(record.get("expected_response") or "").strip()
    if not expected_response:
        raise TrainingDataError("approved record requires expected_response")

    messages: list[dict[str, Any]] = []
    if record.get("system_instruction"):
        messages.append(
            {"role": "system", "content": record["system_instruction"]}
        )
    messages.append({"role": "user", "content": record["user_message"]})
    for call in record["tool_calls"]:
        messages.append(
            {
                "role": "assistant",
                "tool_call": {
                    "name": call["name"],
                    "arguments": call["arguments"],
                },
            }
        )
        messages.append(
            {
                "role": "tool",
                "name": call["name"],
                "content": call["result"],
            }
        )
    messages.append({"role": "assistant", "content": expected_response})
    return {
        "schema_version": SCHEMA_VERSION,
        "scenario_id": record["scenario_id"],
        "messages": messages,
        "metadata": {
            "source_collection_time": record.get("collected_at"),
            "product_data_source": "Open Food Facts",
            "human_reviewed": True,
        },
    }


def export_file(
    input_path: Path, output_path: Path, overwrite: bool = False
) -> tuple[int, int]:
    records = read_jsonl(input_path)
    exported: list[dict[str, Any]] = []
    skipped = 0
    for record in records:
        try:
            exported.append(export_record(record))
        except TrainingDataError:
            skipped += 1
    write_jsonl(output_path, exported, overwrite=overwrite)
    return len(exported), skipped


def validate_file(path: Path, collected: bool = False) -> tuple[int, int]:
    records = read_jsonl(path)
    valid = 0
    invalid = 0
    seen_ids: set[str] = set()
    for record in records:
        errors = (
            validate_collected_record(record)
            if collected
            else validate_scenario(record)
        )
        scenario_id = str(record.get("scenario_id") or "").strip()
        if scenario_id in seen_ids:
            errors.append("scenario_id is duplicated")
        if scenario_id:
            seen_ids.add(scenario_id)
        if errors:
            invalid += 1
            print(
                f"Line {record.get('_input_line')}: INVALID: " + "; ".join(errors)
            )
        else:
            valid += 1
            print(f"Line {record.get('_input_line')}: valid")
    return valid, invalid


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect, validate, and export reviewed AI tool-training data"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate_scenarios = commands.add_parser(
        "validate-scenarios", help="Validate human-authored input scenarios"
    )
    validate_scenarios.add_argument("--input", type=Path, required=True)

    validate_records = commands.add_parser(
        "validate-records", help="Validate collected training records"
    )
    validate_records.add_argument("--input", type=Path, required=True)

    collect = commands.add_parser(
        "collect", help="Call the feeder and create reviewable JSONL records"
    )
    collect.add_argument("--input", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--overwrite", action="store_true")
    collect.add_argument("--fail-fast", action="store_true")
    collect.add_argument(
        "--delay-seconds",
        type=float,
        default=1.0,
        help="Pause between scenarios to reduce API pressure (default: 1.0)",
    )

    export = commands.add_parser(
        "export", help="Export only approved records with expected responses"
    )
    export.add_argument("--input", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    try:
        if args.command == "validate-scenarios":
            valid, invalid = validate_file(args.input, collected=False)
            print(f"Summary: {valid} valid, {invalid} invalid")
            if invalid:
                parser.exit(1)
        elif args.command == "validate-records":
            valid, invalid = validate_file(args.input, collected=True)
            print(f"Summary: {valid} valid, {invalid} invalid")
            if invalid:
                parser.exit(1)
        elif args.command == "collect":
            if args.delay_seconds < 0:
                raise TrainingDataError("--delay-seconds cannot be negative")
            completed, failed = collect_file(
                args.input,
                args.output,
                overwrite=args.overwrite,
                delay_seconds=args.delay_seconds,
                fail_fast=args.fail_fast,
            )
            print(f"Collection complete: {completed} completed, {failed} failed")
        else:
            exported, skipped = export_file(
                args.input, args.output, overwrite=args.overwrite
            )
            print(f"Export complete: {exported} exported, {skipped} skipped")
    except TrainingDataError as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
