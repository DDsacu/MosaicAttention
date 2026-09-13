from evaluation.summarize_pooling_collapse_multitask import nested_metric


def test_nested_metric_preserves_decimal_point_in_geometry_metric_name() -> None:
    unit = {
        "reconstruction": {"completion_ratio@0.05": 0.75},
    }

    assert (
        nested_metric(
            unit,
            "reconstruction.completion_ratio@0.05",
            task="geometry",
        )
        == 0.75
    )


def test_nested_metric_reads_camera_metric() -> None:
    unit = {"metrics": {"auc@3": 0.25}}

    assert nested_metric(unit, "auc@3", task="camera") == 0.25
