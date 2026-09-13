import numpy as np
import torch

from evaluation.analyze_dual_intersection_budget import (
    intersection_row_values,
    summarize_values,
)


def test_identical_topk_exactly_fills_budget():
    scores = torch.tensor([[[[4.0, 3.0, 2.0, 1.0]]]])
    values = intersection_row_values(scores, scores.clone(), keep_count=2)
    assert values["intersection_count"].tolist() == [2.0]
    assert values["coverage"].tolist() == [1.0]
    assert values["jaccard"].tolist() == [1.0]


def test_partial_overlap_reports_fill_fraction():
    average = torch.tensor([[[[4.0, 3.0, 2.0, 1.0]]]])
    maximum = torch.tensor([[[[4.0, 1.0, 3.0, 2.0]]]])
    values = intersection_row_values(average, maximum, keep_count=2)
    summary = summarize_values(values["coverage"], values["jaccard"])
    assert values["intersection_count"].tolist() == [1.0]
    assert summary["exact_sufficient_rate"] == 0.0
    assert summary["mean_intersection_coverage"] == 0.5
    assert summary["mean_required_fill_fraction"] == 0.5
    assert np.isclose(summary["mean_jaccard"], 1.0 / 3.0)
