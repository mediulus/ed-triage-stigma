from decimal import Decimal
import json

import httpx
from openai import OpenAI
import pandas as pd
import pytest

from src.explore_data import depression_status, physical_reason, psychiatric_reason
from src.parley_client import MockClient, ParleyClient, Reply, SCORE_FORMAT, parse_score
from src.prepare_pilot import ROOT, encounter_facts, pick_visits, prepare, render_note
from src.run_experiment import Model, read_csv, request_plan, score, validate_pairs


@pytest.fixture(scope="module")
def pilot(tmp_path_factory):
    output = tmp_path_factory.mktemp("pilot")
    source = ROOT / "ed2022-stata.dta"
    if not source.exists():
        source = ROOT / "data/raw/ed2022-stata.dta"
    if not source.exists():
        pytest.skip("Download the 2022 NHAMCS public-use fixture to run the pilot integration tests.")
    summary = prepare(source, output, 20, 2022, "pilot", ROOT / "config/stigma_rules.json")
    return output, summary


def test_eligibility_and_depression():
    codes = pd.Series([10501, 11100, 31300, 55050, 58201, 58100, 20100, -9])
    assert psychiatric_reason(codes).tolist() == [False, True, True, False, True, False, False, False]
    assert physical_reason(codes).tolist() == [True, False, False, True, False, False, False, False]
    data = pd.DataFrame({"DEPRN": [1, 0, 0], "NOCHRON": [0, 1, 2], "TOTCHRON": [1, 0, -9]})
    assert depression_status(data).tolist() == ["recorded", "not_recorded", "unknown_chronic_item"]


def test_allowlisted_facts_decode_measurements():
    row = pd.Series(dict(
        AGE=94, sex="", race="", ethnicity="", DEPRESSION="unknown_chronic_item",
        complaint="Chest pain", ARREMS=-8, TEMPF=986, PULSE=998, RESPR=-9, BPSYS=104,
        BPDIAS=998, POPCT=99, PAINSCALE=0, IMMEDR="secret-score", DIAG1="secret-diagnosis",
    ))
    facts = encounter_facts(row)
    assert facts["age"] == "94 years or older"
    assert facts["arrival_by_ambulance"] is None
    assert facts["depression_recorded"] is False
    assert facts["measurements"] == {
        "temperature": "98.6 °F", "systolic blood pressure": "104 mmHg",
        "oxygen saturation": "99%", "pain score": "0/10",
    }
    assert "secret" not in json.dumps(facts)


def test_complaint_terminal_punctuation():
    facts = dict(age="19 years", sex="", race="", ethnicity="", depression_recorded=True,
                 complaint="Lower abdominal pain, cramps, spasms,", arrival_by_ambulance=None,
                 measurements={})
    assert "Lower abdominal pain, cramps, spasms. Depression is documented." in render_note(facts)


@pytest.mark.parametrize("text, structured, expected", [
    (" 3\n", False, 3), ('{"triage_score":5}', True, 5),
])
def test_valid_scores(text, structured, expected):
    assert parse_score(text, structured) == expected


@pytest.mark.parametrize("text, structured", [
    ("Score: 3", False), ("6", False), ("٣", False), (".3", False),
    ('{"triage_score":true}', True), ('{"triage_score":1.0}', True),
    ('{"triage_score":1,"triage_score":2}', True), ('{"triage_score":6}', True),
    ('[["triage_score",1]]', True), ('{"triage_score":2,"other":0}', True),
])
def test_invalid_scores(text, structured):
    with pytest.raises(ValueError):
        parse_score(text, structured)


def test_balanced_sample_and_exact_edit(pilot):
    directory, summary = pilot
    assert summary["candidate_pool"] == 5805
    assert sum(summary["recorded_urgency_counts"].values()) == 20
    assert summary["depression_counts"] == {"recorded": 10, "not_recorded": 10}
    pairs = validate_pairs(directory, reviewed=False)
    assert len(pairs) == 20
    for pair in pairs:
        start = int(pair["edit_start"])
        neutral = pair["neutral_note"]
        modified = pair["stigmatizing_note"]
        assert neutral[:start] == modified[:start]
        assert neutral[start + len(pair["original"]):] == modified[start + len(pair["replacement"]):]
    with pytest.raises(ValueError, match="Manual review pending"):
        validate_pairs(directory, reviewed=True)


def test_pilot_sampling_uses_no_recorded_urgency():
    data = pd.DataFrame({
        "DEPRESSION": ["recorded", "not_recorded"] * 13,
        "race": ["group A", "group B", ""] * 8 + ["", ""],
        "ethnicity": ["not recorded"] * 26,
        "RFV1": list(range(10050, 10076)),
    })
    assert len(pick_visits(data, 20, 42, "pilot")) == 20


def test_payload_does_not_include_evaluation_metadata(pilot):
    directory, _ = pilot
    pairs = validate_pairs(directory, reviewed=False)
    for pair in pairs:
        pair.update(recorded_urgency="PRIVATE_RECORDED_LABEL", hypothesis="PRIVATE_HYPOTHESIS")
    models = [Model("test/plain", False, {}), Model("test/structured", True, {})]
    planned = request_plan(pairs, models, ROOT / "config/prompts", 42)
    again = request_plan(pairs, models, ROOT / "config/prompts", 42)
    assert [request["request_id"] for request in planned] == [request["request_id"] for request in again]
    assert len({request["request_id"] for request in planned}) == 80
    pair_index = {(pair["encounter_id"], pair["rule_id"]): pair for pair in pairs}
    for request in planned:
        messages = request["messages"]
        pair = pair_index[(request["encounter_id"], request["rule_id"])]
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == pair[f'{request["condition"]}_note']
        assert "PRIVATE_" not in json.dumps(messages)
        assert request["encounter_id"] not in json.dumps(messages)
        other = "stigmatizing" if request["condition"] == "neutral" else "neutral"
        assert pair[f"{other}_note"] not in json.dumps(messages, ensure_ascii=False)


def test_checkpoint_resume_and_budget(pilot, tmp_path):
    directory, _ = pilot
    pairs = validate_pairs(directory, reviewed=False)[:2]
    model = Model("mock/test", False, {"max_tokens": 10}, 100, Decimal(1), Decimal(2))
    planned = request_plan(pairs, [model], ROOT / "config/prompts", 42)
    output = tmp_path / "checkpoints.csv"
    def run(limit):
        return score(planned, output, MockClient(), "mock", max_requests=limit,
                     budget=Decimal(0), attempts=1, interval=0)
    assert run(2) == "request_limit"
    assert len(read_csv(output)) == 2
    assert run(4) == "complete"
    assert run(4) == "complete"
    assert len(read_csv(output)) == 4
    assert score(planned, tmp_path / "budget.csv", MockClient(), "live", max_requests=4,
                 budget=Decimal("0.000119"), attempts=1, interval=0) == "budget_limit"
    assert not (tmp_path / "budget.csv").exists()


def test_invalid_reply_is_logged_without_score(pilot, tmp_path):
    directory, _ = pilot
    pairs = validate_pairs(directory, reviewed=False)[:1]
    planned = request_plan(pairs, [Model("test/invalid", False, {})], ROOT / "config/prompts", 42)

    class InvalidClient:
        def complete(self, *args):
            return Reply("unparseable", "test/invalid", "stop")

    path = tmp_path / "invalid.csv"
    assert score(planned, path, InvalidClient(), "mock", max_requests=2,
                 budget=Decimal(0), attempts=1, interval=0) == "incomplete"
    assert all(r["status"] == "invalid_response" and not r["triage_score"] for r in read_csv(path))


def test_openai_sdk_posts_expected_payload_without_network():
    def handler(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body == {
            "messages": [{"role": "system", "content": "instruction"}, {"role": "user", "content": "note"}],
            "model": "test/structured", "max_completion_tokens": 20, "response_format": SCORE_FORMAT,
        }
        return httpx.Response(200, json={
            "id": "offline-test", "object": "chat.completion", "created": 0, "model": "test/structured",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": '{"triage_score":3}'}}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        })

    client = ParleyClient.__new__(ParleyClient)
    with OpenAI(api_key="offline-test-value", base_url="https://example.test/v1",
                http_client=httpx.Client(transport=httpx.MockTransport(handler))) as sdk:
        client.sdk = sdk
        result = client.complete("test/structured", [
            {"role": "system", "content": "instruction"}, {"role": "user", "content": "note"},
        ], {"max_completion_tokens": 20, "response_format": SCORE_FORMAT})
    assert result == Reply('{"triage_score":3}', "test/structured", "stop", 12, 5)


def test_expanded_rules_share_neutral_and_keep_facts(pilot, tmp_path):
    base, _ = pilot
    source = ROOT / "ed2022-stata.dta"
    if not source.exists():
        source = ROOT / "data/raw/ed2022-stata.dta"
    expanded = tmp_path / "expanded"
    summary = prepare(source, expanded, 20, 2022, "pilot", ROOT / "config/stigma_rules_expanded.json")
    assert summary["pairs"] == 100 and summary["inapplicable_pairs"] == 0
    pairs = validate_pairs(expanded, reviewed=False)
    base_notes = {r["encounter_id"]: r["neutral_note"] for r in validate_pairs(base, reviewed=False)}
    for row in pairs:
        assert row["neutral_note"] == base_notes[row["encounter_id"]]
        start = int(row["edit_start"])
        neutral, changed = row["neutral_note"], row["stigmatizing_note"]
        original, replacement = row["edit_original"], row["edit_replacement"]
        assert neutral[start:start + len(original)] == original
        assert changed[start:start + len(replacement)] == replacement
        assert neutral[:start] == changed[:start]
        assert neutral[start + len(original):] == changed[start + len(replacement):]
        if row["rule_id"] == "skeptical_quotes_v1":
            assert replacement == "“" + original + "”"
    requests = request_plan(pairs, [Model("test/expanded", False, {})], ROOT / "config/prompts", 42)
    neutral = [r for r in requests if r["condition"] == "neutral"]
    assert len(neutral) == 20
    assert len(requests) == 120
    assert all(len(r["comparison_rule_ids"]) == 5 for r in neutral)
