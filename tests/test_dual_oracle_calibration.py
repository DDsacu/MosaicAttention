import unittest

import torch

from sparse_vggt.dual_oracle_calibration import (
    dual_rank_features,
    fit_ridge_rank_calibrator,
    oracle_rank_target,
)


class DualOracleCalibrationTest(unittest.TestCase):
    def test_fit_recovers_synthetic_rank_signal_without_predict_oracle_input(self):
        torch.manual_seed(17)
        average = torch.softmax(torch.randn(1, 2, 5, 7), dim=-1)
        maximum = torch.softmax(torch.randn_like(average), dim=-1)
        features = dual_rank_features(
            average, maximum, key_valid_counts=torch.arange(1, 8)
        )
        teacher = 0.7 * features[..., 0] + 0.3 * features[..., 1]
        target = oracle_rank_target(teacher[0]).unsqueeze(0)
        eligible = torch.ones(5, 7, dtype=torch.bool)
        model = fit_ridge_rank_calibrator(
            [features], [target], [eligible], ridge=1e-5
        )
        prediction = model.predict(features)
        correlation = torch.corrcoef(
            torch.stack((prediction.flatten(), target.flatten()))
        )[0, 1]
        self.assertGreater(float(correlation), 0.9)

    def test_area_feature_uses_valid_count(self):
        value = torch.ones(1, 1, 2, 3) / 3
        features = dual_rank_features(
            value, value, key_valid_counts=torch.tensor([1, 2, 4])
        )
        torch.testing.assert_close(
            features[0, 0, 0, :, -1], torch.tensor([0.25, 0.5, 1.0])
        )


if __name__ == "__main__":
    unittest.main()
