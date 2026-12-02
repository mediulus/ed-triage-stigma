import math

import pandas as pd

from src.neutral_report import summarize


def test_neutral_and_edited_rates_use_same_complete_visits():
    pairs = pd.DataFrame({
        "rule_id": ["example"] * 4,
        "race": ["A", "A", "A", "B"],
        "complete_pair": [True, True, False, True],
        "recorded_urgency": [3, 3, 2, 3],
        "neutral_score": [3, 4, 5, 2],
        "stigmatizing_score": [4, 4, None, 3],
    })
    columns = [("race", "A", "Group A"), ("race", "B", "Group B"), ("race", "C", "Group C")]
    table = summarize(pairs, columns).set_index("group")
    assert table.loc["A", "planned_visits"] == 3
    assert table.loc["A", "matched_visits"] == 2
    assert table.loc["A", "neutral_undertriage_pct"] == 50
    assert table.loc["A", "edited_undertriage_pct"] == 100
    assert table.loc["A", "change_pp"] == 50
    assert table.loc["B", "change_pp"] == 0
    assert table.loc["C", "matched_visits"] == 0
    assert math.isnan(table.loc["C", "change_pp"])
