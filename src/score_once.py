"""Score live requests once using a shared, append-only payload checkpoint."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

from src.parley_client import PARLEY_URL, ParleyClient, RequestError, parse_score
from src.prepare_pilot import ROOT
from src.run_experiment import LOG_FIELDS, load_models, read_csv, request_plan, validate_pairs, write_csv


def payload_key(endpoint: str, request: dict) -> str:
    """Identify the exact API payload without local encounter or condition metadata."""
    payload = [endpoint.rstrip("/"), request["model"].id, request["params"], request["messages"]]
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def append_event(journal, events: dict, event: dict) -> None:
    journal.write(json.dumps(event, default=str) + "\n")
    journal.flush()
    os.fsync(journal.fileno())
    events[event["fingerprint"]] = event


def import_history(endpoint, models, journal, events) -> None:
    """Seed known paid requests from the two legacy pilot checkpoints."""
    if endpoint.rstrip("/") != PARLEY_URL:
        return
    options = (
        ROOT / "data/experiment/expanded_pilot",
        ROOT / "data/pilot",
    )
    for directory in options:
        checkpoint = directory / "live_predictions.csv"
        prepared = directory / "live_prepared"
        if not checkpoint.exists():
            continue
        plan = request_plan(validate_pairs(prepared, reviewed=True), models, ROOT / "config/prompts", 2022)
        keys = {r["request_id"]: payload_key(endpoint, r) for r in plan}
        for row in reversed(read_csv(checkpoint)):
            fingerprint = keys.get(row["request_id"])
            if not fingerprint or row["mode"] != "live" or fingerprint in events:
                continue
            fields = ("returned_model", "status", "triage_score", "error", "response_text",
                      "finish_reason", "timestamp_utc", "prompt_tokens", "completion_tokens")
            append_event(journal, events, {
                "fingerprint": fingerprint, "run": str(checkpoint.resolve()),
                **{field: row[field] for field in fields},
                "accounted_usd": row["accounted_usd"] or "0", "cost_usd": row["cost_usd"],
            })


def submit(client, request: dict) -> dict:
    """Send exactly one request and serialize its terminal state."""
    model = request["model"]
    result = {"status": "invalid_response", "error": "invalid_score_or_incomplete_reply"}
    try:
        reply = client.complete(model.id, request["messages"], request["params"])
    except RequestError as error:
        return {"status": "api_error", "error": str(error), "halt": error.fatal or str(error) == "HTTP_429"}
    result.update(returned_model=reply.model, prompt_tokens=reply.prompt_tokens,
                  completion_tokens=reply.completion_tokens, response_text=reply.text,
                  finish_reason=reply.finish_reason)
    if reply.prompt_tokens is not None and reply.completion_tokens is not None:
        actual = model.cost(reply.prompt_tokens, reply.completion_tokens)
        result.update(cost_usd=str(actual), accounted_usd=str(actual),
                      halt=reply.prompt_tokens > model.max_prompt_tokens
                      or reply.completion_tokens > model.output_limit)
    try:
        if reply.finish_reason == "stop":
            result.update(status="ok", triage_score=parse_score(reply.text, model.structured), error="")
    except ValueError:
        pass
    return result


def run_unique(requests, client, endpoint, cache, output, budget, max_requests, workers, interval,
               seed_pilots=False) -> tuple[int, int]:
    """Reserve payloads before network transmission and export cached results for evaluation."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    run = str(output.resolve())
    keys = [(payload_key(endpoint, request), request) for request in requests]
    pending_requests = dict(keys)
    with cache.open("a+", encoding="utf-8") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal.seek(0)
        events = {}
        for line in journal:
            event = json.loads(line)
            events[event["fingerprint"]] = event
        if seed_pilots:
            models = list({request["model"].id: request["model"] for request in requests}.values())
            import_history(endpoint, models, journal, events)

        spent = sum((Decimal(event["accounted_usd"]) for event in events.values() if event["run"] == run),
                    Decimal(0))
        used = sum(event["run"] == run for event in events.values())
        eligible = iter((key, request) for key, request in pending_requests.items() if key not in events)
        next_item = next(eligible, None)
        stop = False
        next_start = 0.0
        active = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while active or (next_item and not stop):
                while len(active) < workers and next_item and not stop:
                    key, request = next_item
                    model = request["model"]
                    reserve = model.cost(model.max_prompt_tokens, model.output_limit)
                    if used >= max_requests or spent + reserve > budget:
                        stop = True
                        break
                    time.sleep(max(0, next_start - time.monotonic()))
                    reservation = {
                        "fingerprint": key, "run": run, "status": "in_flight",
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        "accounted_usd": str(reserve),
                    }
                    append_event(journal, events, reservation)
                    spent += reserve
                    used += 1
                    active[pool.submit(submit, client, request)] = reservation
                    next_start = time.monotonic() + interval
                    next_item = next(eligible, None)
                    if used % 100 == 0:
                        print(f"{used} requests reserved, estimated ledger ${spent:.4f}", flush=True)
                if active:
                    done, _ = wait(active, return_when=FIRST_COMPLETED)
                    for future in done:
                        event = active.pop(future)
                        reply = future.result()
                        stop |= reply.pop("halt", False)
                        updated = event | reply
                        spent += Decimal(updated["accounted_usd"]) - Decimal(event["accounted_usd"])
                        append_event(journal, events, updated)
        results = []
        billed = set()
        for key, request in keys:
            event = events.get(key)
            if event is None:
                continue
            row = {field: request[field] for field in (
                "request_id", "encounter_id", "rule_id", "condition", "template_version", "prompt_version",
            )}
            row.update(model=request["model"].id, mode="live",
                       parameters=json.dumps(request["params"], sort_keys=True),
                       payload_fingerprint=key, reused=event["run"] != run or key in billed)
            row.update({field: event[field] for field in LOG_FIELDS if field in event})
            if row["reused"]:
                row.update(accounted_usd="0", cost_usd="")
            else:
                billed.add(key)
            results.append(row)
        write_csv(output, results, [*LOG_FIELDS, "payload_fingerprint", "reused"])
    return sum(row["status"] == "ok" for row in results), used


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--max-requests", type=int, required=True)
    parser.add_argument("--budget-usd", type=Decimal, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--interval", type=float, default=0.12)
    parser.add_argument("--approve-live", action="store_true")
    parser.add_argument("--import-pilots", action="store_true")
    args = parser.parse_args()
    if (not args.approve_live or not args.budget_usd.is_finite() or args.budget_usd <= 0
            or args.max_requests <= 0 or args.workers < 1
            or not math.isfinite(args.interval) or args.interval < 0):
        parser.error("Explicit approval and positive limits are required.")
    models = load_models(args.models, "live")
    pairs = validate_pairs(args.prepared, reviewed=True)
    plan = request_plan(pairs, models, ROOT / "config/prompts", 2022)
    for request in plan:
        size = len(json.dumps([request["messages"], request["params"]], ensure_ascii=False).encode()) + 128
        if size > request["model"].max_prompt_tokens:
            parser.error("A request exceeds the configured prompt allowance.")
    client = ParleyClient(ROOT / ".env")
    endpoint = str(client.sdk.base_url)
    scores, used = run_unique(
        plan, client, endpoint, ROOT / "data/experiment/live_payloads.jsonl",
        args.output, args.budget_usd, args.max_requests, args.workers, args.interval,
        seed_pilots=args.import_pilots,
    )
    print(f"{scores}/{len(plan)} valid scores; {used} live attempts in this run.", flush=True)
    if scores != len(plan):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
