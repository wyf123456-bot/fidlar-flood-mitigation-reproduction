import unittest

import numpy as np
import pandas as pd

from src.fidlar_core import (
    FEATURE_COLUMNS,
    FUTURE_COVARIATES,
    PAST_HOURS,
    FORECAST_HOURS,
    WATER_COLUMNS,
    prepare_windows,
)


class PrepareWindowsTests(unittest.TestCase):
    def test_windows_have_expected_dimensions_and_chronological_embargo(self):
        rows = 1200
        frame = pd.DataFrame(
            np.arange(rows * len(FEATURE_COLUMNS), dtype=np.float32).reshape(
                rows, len(FEATURE_COLUMNS)
            ),
            columns=FEATURE_COLUMNS,
        )
        result = prepare_windows(frame, stride=1, train_fraction=0.6, validation_fraction=0.2)

        self.assertEqual(
            result.x_train.shape[1],
            PAST_HOURS * len(FEATURE_COLUMNS)
            + FORECAST_HOURS * len(FUTURE_COVARIATES),
        )
        self.assertEqual(result.y_train.shape[1], FORECAST_HOURS * len(WATER_COLUMNS))
        self.assertGreater(len(result.x_train), 0)
        self.assertGreater(len(result.x_val), 0)
        self.assertGreater(len(result.x_test), 0)
        self.assertTrue(np.all(np.isfinite(result.x_train)))
        self.assertTrue(np.all(np.isfinite(result.y_train)))
        self.assertLess(result.y_train_ft.max(), result.y_val_ft.min())
        self.assertLess(result.y_val_ft.max(), result.y_test_ft.min())

    def test_constant_columns_are_scaled_without_division_by_zero(self):
        frame = pd.DataFrame(
            np.ones((1200, len(FEATURE_COLUMNS)), dtype=np.float32),
            columns=FEATURE_COLUMNS,
        )
        result = prepare_windows(frame, stride=6)

        self.assertTrue(np.all(np.isfinite(result.x_train)))
        self.assertTrue(np.all(np.isfinite(result.y_train)))
        np.testing.assert_array_equal(result.y_train, 0.0)

    def test_rejects_too_short_data(self):
        frame = pd.DataFrame(
            np.ones((80, len(FEATURE_COLUMNS)), dtype=np.float32),
            columns=FEATURE_COLUMNS,
        )
        with self.assertRaises(ValueError):
            prepare_windows(frame)


if __name__ == "__main__":
    unittest.main()
