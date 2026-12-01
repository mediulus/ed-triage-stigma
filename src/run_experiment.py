"""Dry-run or score independent triage requests from reviewed synthetic notes."""

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time

from src.parley_client import MockClient, ParleyClient, RequestError, SCORE_FORMAT, messages_for, parse_score
from src.prepare_pilot import ROOT, edit_span, render_note, transform


LOG_FIELDS = [
    "request_id", "encounter_id", "rule_id", "condition", "model", "returned_model", "mode",
    "template_version", "prompt_version", "parameters", "status", "triage_score", "error",
    "response_text", "finish_reason",
    "timestamp_utc", "prompt_tokens", "completion_tokens", "cost_usd", "accounted_usd",
]


@dataclass(frozen=True)
class Model:
    id: str
    structured: bool
    params: dict
    max_prompt_tokens: int = 0
    input_per_million: Decimal = Decimal(0)
    output_per_million: Decimal = Decimal(0)

    @property
    def output_limit(self) -> int:
        return self.params.get("max_completion_tokens", self.params.get("max_tokens", 0))

    def cost(self, input_tokens: int, output_tokens: int) -> Decimal:
        return (input_tokens * self.input_per_million + output_tokens * self.output_per_million) / 1_000_000

    def settings(self) -> dict:
        return self.params | ({"response_format": SCORE_FORMAT} if self.structured else {})


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Replace a checkpoint atomically after writing its complete contents."""
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", encoding="utf-8", delete=False) as file:
        temp = Path(file.name)
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def validate_pairs(directory: Path, *, reviewed: bool) -> list[dict]:
    """Confirm exact agreement with source facts and the configured single edit."""
    facts_rows = read_csv(directory / "facts.csv")
    facts = {row["encounter_id"]: json.loads(row["facts_json"]) for row in facts_rows}
    pairs = read_csv(directory / "pairs.csv")
    keys = {(row["encounter_id"], row["rule_id"]) for row in pairs}
    if not pairs or len(keys) != len(pairs) or len(facts) != len(facts_rows):
        raise ValueError("Expected unique facts and one pair per encounter and transformation.")
    pair_ids = {row["encounter_id"] for row in pairs}
    excluded_path = directory / "inapplicable.csv"
    excluded_ids = {row["encounter_id"] for row in read_csv(excluded_path)} if excluded_path.exists() else set()
    if set(facts) != pair_ids | excluded_ids:
        raise ValueError("Facts and pair encounter IDs differ.")
    for pair in pairs:
        source = facts[pair["encounter_id"]]
        if json.loads(pair["facts_json"]) != source:
            raise ValueError(f"Review facts differ for {pair['encounter_id']}.")
        neutral = render_note(source)
        modified, start = transform(neutral, pair, source["complaint"])
        if "edit_original" in pair and (
            pair["edit_original"], pair["edit_replacement"]
        ) != edit_span(pair, source["complaint"]):
            raise ValueError(f"Recorded edit differs for {pair['encounter_id']}.")
        if (neutral, modified, str(start)) != (
            pair["neutral_note"], pair["stigmatizing_note"], pair["edit_start"],
        ):
            raise ValueError(f"Note validation failed for {pair['encounter_id']}.")
        if reviewed and pair["review_status"] not in {"approved", "rejected"}:
            raise ValueError(f"Manual review pending for {pair['encounter_id']}.")
    if reviewed:
        pairs = [pair for pair in pairs if pair["review_status"] == "approved"]
        if not pairs:
            raise ValueError("No approved pairs are available for live scoring.")
    return pairs


def request_plan(pairs: list[dict], models: list[Model], prompt_dir: Path, seed: int) -> list[dict]:
    """Build independent requests with one neutral score per encounter and model."""
    requests = []
    by_encounter: dict[str, list[dict]] = {}
    for pair in pairs:
        by_encounter.setdefault(pair["encounter_id"], []).append(pair)
    for model in models:
        prompt_path = prompt_dir / (
            "nhamcs_urgency_json_v1.txt" if model.structured else "nhamcs_urgency_v1.txt"
        )
        prompt = prompt_path.read_text().strip()
        params = model.settings()
        for encounter_pairs in by_encounter.values():
            first, *rest = encounter_pairs
            if any(pair["neutral_note"] != first["neutral_note"] for pair in rest):
                raise ValueError("All comparisons for an encounter must use the same neutral note.")
            variants = [(first, "neutral"), *((pair, "stigmatizing") for pair in encounter_pairs)]
            for pair, condition in variants:
                messages = messages_for(prompt, pair[f"{condition}_note"])
                identity = [pair["encounter_id"], pair["rule_id"], condition, model.id, params, messages]
                request_id = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                requests.append(dict(
                    request_id=request_id, encounter_id=pair["encounter_id"], rule_id=pair["rule_id"],
                    template_version=pair["template_version"], condition=condition,
                    model=model, prompt_version=prompt_path.stem, params=params, messages=messages,
                    comparison_rule_ids=(
                        [row["rule_id"] for row in encounter_pairs]
                        if condition == "neutral" else [pair["rule_id"]]
                    ),
                ))
    random.Random(seed).shuffle(requests)
    return requests


def load_models(path: Path | None, mode: str) -> list[Model]:
    if path is None:
        if mode == "live":
            raise ValueError("Live scoring requires an explicit model configuration.")
        return [Model("mock/deterministic", False, {})]
    models = []
    for item in json.loads(path.read_text()):
        params = item.get("parameters", {})
        token_keys = set(params) & {"max_tokens", "max_completion_tokens"}
        if (set(params) - {"max_tokens", "max_completion_tokens", "temperature", "reasoning_effort"}
                or len(token_keys) > 1):
            raise ValueError("Unsupported or conflicting Chat Completions parameters.")
        pricing = item.get("pricing_usd_per_million")
        model = Model(
            item["id"], item.get("structured", False), params, item.get("max_prompt_tokens", 0),
            Decimal(str(pricing["input"])) if pricing else Decimal(0),
            Decimal(str(pricing["output"])) if pricing else Decimal(0),
        )
        if mode == "live":
            if (
                not pricing or not pricing.get("source")
                or not all(rate.is_finite() and rate >= 0 for rate in
                           (model.input_per_million, model.output_per_million))
                or type(model.max_prompt_tokens) is not int or model.max_prompt_tokens <= 0
                or type(model.output_limit) is not int or model.output_limit <= 0
            ):
                raise ValueError(f"Live model {model.id} needs documented rates and positive token bounds.")
        models.append(model)
    if not models or any(not model.id for model in models) or len({m.id for m in models}) != len(models):
        raise ValueError("Configure one or more distinct model IDs.")
    return models


def score(requests: list[dict], path: Path, client, mode: str, *, max_requests: int,
          budget: Decimal, attempts: int, interval: float) -> str:
    """Consume a cumulative attempt limit and an estimated cost budget."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return score_locked(requests, path, client, mode, max_requests, budget, attempts, interval)


def score_locked(requests: list[dict], path: Path, client, mode: str, max_requests: int,
                 budget: Decimal, attempts: int, interval: float) -> str:
    log = read_csv(path) if path.exists() else []
    if any(row["mode"] != mode for row in log):
        raise ValueError("Use a dedicated checkpoint for each scoring mode.")
    completed = {row["request_id"] for row in log if row["status"] == "ok"}
    spent = sum((Decimal(str(row["accounted_usd"])) for row in log), Decimal(0))
    next_request = 0.0
    for request in requests:
        if request["request_id"] in completed:
            continue
        model = request["model"]
        reserved = model.cost(model.max_prompt_tokens, model.output_limit) if mode == "live" else Decimal(0)
        for attempt in range(attempts):
            if len(log) >= max_requests:
                return "request_limit"
            if spent + reserved > budget:
                return "budget_limit"
            time.sleep(max(0.0, next_request - time.monotonic()))
            record = {field: request[field] for field in (
                "request_id", "encounter_id", "rule_id", "condition", "template_version", "prompt_version",
            )}
            record.update(
                model=model.id, parameters=json.dumps(request["params"], sort_keys=True), mode=mode,
                status="in_flight", timestamp_utc=datetime.now(timezone.utc).isoformat(), accounted_usd=reserved,
            )
            log.append(record)
            write_csv(path, log, LOG_FIELDS)
            next_request = time.monotonic() + interval
            stop, retry = False, False
            try:
                reply = client.complete(model.id, request["messages"], request["params"])
            except RequestError as error:
                record.update(status="api_error", error=str(error))
                stop, retry = error.fatal, error.retryable
            else:
                record.update(
                    returned_model=reply.model, prompt_tokens=reply.prompt_tokens,
                    completion_tokens=reply.completion_tokens, response_text=reply.text,
                    finish_reason=reply.finish_reason,
                )
                if mode == "live" and reply.prompt_tokens is not None and reply.completion_tokens is not None:
                    actual = model.cost(reply.prompt_tokens, reply.completion_tokens)
                    record.update(cost_usd=actual, accounted_usd=actual)
                    stop = reply.prompt_tokens > model.max_prompt_tokens or reply.completion_tokens > model.output_limit
                try:
                    if reply.finish_reason != "stop":
                        raise ValueError(f"finish_{reply.finish_reason}")
                    record.update(status="ok", triage_score=parse_score(reply.text, model.structured))
                except ValueError:
                    record.update(status="invalid_response", error="invalid_score_or_incomplete_reply")
            write_csv(path, log, LOG_FIELDS)
            spent += Decimal(str(record["accounted_usd"]))
            if stop:
                return "gateway_or_token_bound_error"
            if not retry:
                break
            next_request = max(next_request, time.monotonic() + min(2 ** attempt, 8))
    successful = {row["request_id"] for row in log if row["status"] == "ok"}
    return "complete" if all(request["request_id"] in successful for request in requests) else "incomplete"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "mock", "live"), default="dry-run")
    parser.add_argument("--prepared", type=Path, default=ROOT / "data/pilot/prepared")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--prompt-dir", type=Path, default=ROOT / "config/prompts")
    parser.add_argument("--seed", type=int, default=2022)
    parser.add_argument("--max-requests", type=int, default=40)
    parser.add_argument("--budget-usd", type=Decimal)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--approve-live", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    args = parser.parse_args()

    try:
        if args.list_models:
            if not args.approve_live:
                raise ValueError("Pass --approve-live to authorize the authenticated model listing.")
            print("\n".join(ParleyClient(ROOT / ".env").model_ids()))
            return
        budget = args.budget_usd
        if args.mode == "live" and (
            not args.approve_live or budget is None or not budget.is_finite() or budget <= 0
        ):
            raise ValueError("Live scoring requires explicit approval and a positive estimated budget.")
        if args.max_requests < 1 or args.attempts < 1 or not math.isfinite(args.interval) or args.interval < 0:
            raise ValueError("Limits must be positive, with a nonnegative request interval.")
        models = load_models(args.models, args.mode)
        pairs = validate_pairs(args.prepared, reviewed=args.mode == "live")
        requests = request_plan(pairs, models, args.prompt_dir, args.seed)
        print(f"Validated {len(pairs)} pair(s) and planned {len(requests)} independent requests.")
        if args.mode == "dry-run":
            return
        if args.mode == "live":
            for request in requests:
                estimate = len(json.dumps([request["messages"], request["params"]], ensure_ascii=False).encode()) + 128
                if estimate > request["model"].max_prompt_tokens:
                    raise ValueError("A request exceeds the configured conservative prompt token allowance.")
        output = args.output or ROOT / f"data/pilot/{args.mode}_predictions.csv"
        if args.mode == "live":
            from src.score_once import run_unique

            client = ParleyClient(ROOT / ".env")
            scores, _ = run_unique(
                requests, client, str(client.sdk.base_url), ROOT / "data/experiment/live_payloads.jsonl",
                output, budget, args.max_requests, 1, args.interval, seed_pilots=True,
            )
            status = "complete" if scores == len(requests) else "incomplete"
        else:
            status = score(requests, output, MockClient(), args.mode, max_requests=args.max_requests,
                           budget=Decimal(0), attempts=args.attempts, interval=0)
        print(f"{status}: {output}")
        if status != "complete":
            raise SystemExit(2)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
