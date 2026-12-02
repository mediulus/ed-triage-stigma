import pytest
import pandas as pd

from src.final_report import missingness_bounds


def test_missingness_bounds_keep_known_neutral_and_edited_scores():
    data = pd.DataFrame({
        "model": ["model"] * 3,
        "rule_id": ["wording"] * 3,
        "neutral_score": [2, 3, None],
        "stigmatizing_score": [3, None, 2],
        "recorded_urgency": [2, 3, 2],
    })
    result = missingness_bounds(data).iloc[0]
    assert result.planned_pairs == 3
    assert result.missing_neutral == result.missing_edited == 1
    assert result.urgency_change_lower == pytest.approx(-4 / 3)
    assert result.urgency_change_upper == pytest.approx(4 / 3)
    assert result.undertriage_change_lower == 0
    assert result.undertriage_change_upper == pytest.approx(2 / 3)
