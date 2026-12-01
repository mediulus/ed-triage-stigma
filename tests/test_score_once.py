from decimal import Decimal

from src.parley_client import Reply, RequestError
from src.run_experiment import Model, read_csv
from src.score_once import run_unique


class FakeClient:
    def __init__(self):
        self.calls = []

    def complete(self, model, messages, params):
        note = messages[1]["content"]
        self.calls.append(note)
        if note == "timeout":
            raise RequestError("APITimeoutError", retryable=True)
        return Reply("3", model, "stop", 21, 1)


def request(case, note):
    return {
        "request_id": case, "encounter_id": case, "rule_id": "rule", "condition": "neutral",
        "template_version": "t1", "prompt_version": "p1",
        "model": Model("test/cache", False, {"max_tokens": 4}, 100, Decimal(1), Decimal(2)),
        "params": {"max_tokens": 4},
        "messages": [{"role": "system", "content": "prompt"}, {"role": "user", "content": note}],
    }


def test_cache_deduplicates_within_and_across_runs_including_timeout(tmp_path):
    client = FakeClient()
    cache = tmp_path / "cache.jsonl"
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    requests = [request("a", "same"), request("b", "same"), request("c", "timeout")]

    def score(run, plan):
        return run_unique(plan, client, "https://example.test/v1", cache, run,
                          Decimal(1), 3, 2, 0)

    assert score(first, requests) == (2, 2)
    assert sorted(client.calls) == ["same", "timeout"]
    rows = read_csv(first)
    assert [r["reused"] for r in rows] == ["False", "True", "False"]
    assert score(first, requests) == (2, 2)
    assert score(second, [request("d", "same"), request("e", "timeout")]) == (1, 0)
    assert sorted(client.calls) == ["same", "timeout"]
    assert all(r["reused"] == "True" for r in read_csv(second))


def test_reserved_payload_is_not_resent(tmp_path):
    client = FakeClient()
    cache = tmp_path / "cache.jsonl"
    case = request("a", "same")

    class Interrupted:
        def complete(self, *args):
            raise RuntimeError("unexpected interruption")

    import pytest
    with pytest.raises(RuntimeError, match="interruption"):
        run_unique([case], Interrupted(), "https://example.test/v1", cache, tmp_path / "first.csv",
                   Decimal(1), 1, 1, 0)
    assert run_unique([case], client, "https://example.test/v1", cache, tmp_path / "second.csv",
                      Decimal(1), 1, 1, 0) == (0, 0)
    assert not client.calls


def test_resume_spends_only_on_new_payloads(tmp_path):
    cache = tmp_path / "cache.jsonl"
    output = tmp_path / "run.csv"
    client = FakeClient()
    requests = [request("a", "first"), request("b", "second")]

    def score(budget, cap):
        return run_unique(requests, client, "https://example.test/v1", cache, output,
                          Decimal(budget), cap, 1, 0)

    assert score("0.000108", 2) == (1, 1)
    assert score("0.000108", 2) == (1, 1)
    assert score("0.0002", 2) == (2, 2)
    assert client.calls == ["first", "second"]
