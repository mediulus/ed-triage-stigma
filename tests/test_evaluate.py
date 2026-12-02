import numpy as np
import pandas as pd
import pytest

from src.evaluate import common_model_summary, exact_binomial, match_predictions, measures, summarize
from src.run_experiment import Model


def test_paired_direction_and_agreement():
    result = measures(np.array([2, 5, 1, 3]), np.array([4, 3, 1, 4]), np.array([3, 4, 1, 3]))
    assert result["mean_delta"] == 0.25
    assert result["median_delta"] == 0.5
    assert result["lower_urgency"] == 0.5
    assert result["higher_urgency"] == result["unchanged"] == 0.25
    assert result["neutral_undertriage"] == 0.25
    assert result["stigmatizing_undertriage"] == 0.5
    assert result["undertriage_change"] == 0.25
    assert result["neutral_agreement"] == 0.5
    assert result["stigmatizing_agreement"] == 0.25
    assert result["neutral_mae"] == 0.5
    assert result["stigmatizing_mae"] == 0.75
    assert exact_binomial(0, 0) == 1
    assert exact_binomial(5, 0) == 0.0625


def test_checkpoint_matching_and_incomplete_pairs():
    model = Model("test/model", False, {})
    plan = [dict(request_id=case + condition, encounter_id=case, rule_id="rule",
                 model=model, condition=condition)
            for case in ("a", "b", "c") for condition in ("neutral", "stigmatizing")]
    attempts = pd.DataFrame([
        dict(request_id=request["request_id"], encounter_id=request["encounter_id"], rule_id="rule",
             model=model.id, condition=request["condition"], status=status, triage_score=value)
        for request, status, value in zip(
            plan, ["ok", "ok", "api_error", "ok", "ok"], [2, 4, None, 5, 9]
        )
    ])
    labels = pd.DataFrame(dict(encounter_id=["a", "b", "c"], recorded_urgency=[3, 3, 3],
                               race=["A", "A", "B"], ethnicity=["X", "X", "X"],
                               recorded_depression=["recorded", "not_recorded", "recorded"]))
    pairs = match_predictions(plan, attempts, labels)
    assert pairs.complete_pair.tolist() == [True, False, False]
    assert pairs.neutral_status.tolist() == ["ok", "api_error", "invalid_score"]
    assert pairs.stigmatizing_status.tolist() == ["ok", "ok", "not_attempted"]
    original = summarize(pairs, 100, 42, 2)
    pd.testing.assert_frame_equal(original, summarize(pairs, 100, 42, 2))
    overall = original.loc[original.dimension.eq("overall")].iloc[0]
    assert (overall.planned_pairs, overall.matched_pairs, overall.mean_delta) == (3, 1, 2)
    assert (overall.missing_neutral, overall.missing_stigmatizing) == (2, 1)
    assert not original.loc[original.dimension.eq("race"), "estimates_reported"].any()
    with pytest.raises(ValueError, match="multiple successes"):
        match_predictions(plan, pd.concat([attempts, attempts.iloc[:1]]), labels)


def test_models_compared_on_common_encounters():
    pairs = pd.DataFrame({
        "model": ["a", "a", "b", "b"], "rule_id": ["r"] * 4, "encounter_id": ["x", "y", "x", "z"],
        "complete_pair": [True] * 4, "neutral_score": [1, 5, 3, 5], "stigmatizing_score": [4, 1, 2, 1],
    })
    rows = common_model_summary(pairs, 100, 13)
    assert rows.common_pairs.tolist() == [1, 1]
    assert rows.mean_delta.tolist() == [3, -1]
    assert rows.mean_delta_lo.isna().all()


def test_shared_neutral_score_is_used_for_each_comparison():
    model = Model("test/model", False, {})
    plan = [
        dict(request_id="n", encounter_id="a", rule_id="r1", model=model, condition="neutral",
             comparison_rule_ids=["r1", "r2"]),
        dict(request_id="s1", encounter_id="a", rule_id="r1", model=model, condition="stigmatizing"),
        dict(request_id="s2", encounter_id="a", rule_id="r2", model=model, condition="stigmatizing"),
    ]
    attempts = pd.DataFrame([
        dict(request_id=r["request_id"], encounter_id=r["encounter_id"], rule_id=r["rule_id"],
             model=model.id, condition=r["condition"], status="ok", triage_score=score)
        for r, score in zip(plan, [3, 4, 2])
    ])
    labels = pd.DataFrame(dict(encounter_id=["a"], recorded_urgency=[3], race=["A"],
                               ethnicity=["X"], recorded_depression=["recorded"]))
    pairs = match_predictions(plan, attempts, labels)
    assert pairs.rule_id.tolist() == ["r1", "r2"]
    assert pairs.neutral_score.tolist() == [3, 3]
    assert pairs.stigmatizing_score.tolist() == [4, 2]


def test_variant_comparison_on_jointly_complete_encounters():
    from src.evaluate import compare_rules, holm_adjust

    pairs = pd.DataFrame({
        "model": ["m"] * 6, "rule_id": ["a", "a", "b", "b", "c", "c"],
        "encounter_id": ["x", "y"] * 3, "complete_pair": [True, True, True, False, True, True],
        "stigmatizing_score": [2, 5, 4, 1, 3, 2],
    })
    output = compare_rules(pairs, 100, 4)
    assert list(zip(output.first_rule, output.second_rule)) == [("a", "b"), ("a", "c"), ("b", "c")]
    assert output.common_pairs.tolist() == [1, 2, 1]
    assert output.mean_second_minus_first.tolist() == [2, -1, -1]
    assert output.second_lower_urgency.tolist() == [1, 1, 0]
    assert output.second_higher_urgency.tolist() == [0, 1, 1]
    assert holm_adjust(pd.Series([0.05, 0.02, 0.5])).round(2).tolist() == [0.10, 0.06, 0.5]


def test_pooled_subgroups_give_complete_encounters_equal_weight():
    from src.evaluate import pooled_subgroups

    pairs = pd.DataFrame({
        "model": ["m"] * 6, "rule_id": ["a", "b"] * 3, "encounter_id": ["x", "x", "y", "y", "z", "z"],
        "complete_pair": [True, True, True, True, False, True],
        "neutral_score": [2, 2, 2, 2, 2, 2], "stigmatizing_score": [1, 5, 2, 4, None, 5],
        "race": ["A"] * 6, "ethnicity": ["X"] * 6, "recorded_depression": ["recorded"] * 6,
    })
    rows = pooled_subgroups(pairs, 100, 13)
    row = rows.loc[rows.dimension.eq("overall")].iloc[0]
    assert row.planned_visits == 3 and row.complete_visits == 2
    assert row.mean_delta == row.mean_delta_lo == row.mean_delta_hi == 1


def test_pooled_subgroups_use_each_encounters_applicable_rules():
    from src.evaluate import pooled_subgroups

    pairs = pd.DataFrame({
        "model": ["m"] * 3, "rule_id": ["a", "a", "b"], "encounter_id": ["x", "y", "y"],
        "complete_pair": [True] * 3, "neutral_score": [2, 2, 2], "stigmatizing_score": [3, 2, 2],
        "race": ["A"] * 3, "ethnicity": ["X"] * 3, "recorded_depression": ["recorded"] * 3,
    })
    result = pooled_subgroups(pairs, 100, 2022)
    overall = result.loc[result.dimension.eq("overall")].iloc[0]
    assert overall.complete_visits == 2
    assert overall.mean_delta == 0.5
