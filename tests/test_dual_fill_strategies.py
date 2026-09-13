import torch

from evaluation.analyze_dual_fill_strategies import (
    policy_masks,
    reliability,
    variable_topk,
)


def test_variable_topk_obeys_row_counts_and_candidates():
    scores = torch.tensor([[[[4.0, 3.0, 2.0, 1.0], [1.0, 4.0, 3.0, 2.0]]]])
    candidates = torch.tensor([[[[True, False, True, False], [False, True, True, True]]]])
    counts = torch.tensor([[[1, 2]]])
    selected = variable_topk(scores, candidates, counts)
    assert selected.sum(-1).tolist() == [[[1, 2]]]
    assert not bool((selected & ~candidates).any())


def test_all_fill_policies_keep_intersection_and_exact_budget():
    average = torch.tensor([[[[9.0, 8.0, 7.0, 1.0, 0.0]]]])
    maximum = torch.tensor([[[[9.0, 1.0, 8.0, 7.0, 0.0]]]])
    oracle_mass = torch.tensor([[[[1.0, 2.0, 3.0, 4.0, 0.0]]]])
    oracle_pv = torch.tensor([[[[1.0, 4.0, 3.0, 2.0, 0.0]]]])
    masks = policy_masks(
        average, maximum, keep_count=3,
        oracle_mass=oracle_mass, oracle_pv=oracle_pv,
    )
    assert masks
    for mask in masks.values():
        assert mask.sum(-1).tolist() == [[[3]]]
        assert bool(mask[..., 0].all())
        assert bool(mask[..., 2].all())


def test_reliability_is_finite_and_row_local():
    probability = torch.softmax(torch.randn(2, 3, 4, 8), dim=-1)
    for mode in ("topmass", "entropy", "margin"):
        value = reliability(probability, 3, mode)
        assert value.shape == (2, 3, 4)
        assert bool(torch.isfinite(value).all())
        assert bool((value >= 0).all())
