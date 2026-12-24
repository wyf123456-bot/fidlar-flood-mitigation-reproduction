"""Small, independent partial reproduction of FIDLAr's water-level evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd


DATA_URL = (
    "https://raw.githubusercontent.com/JimengShi/FIDLAR/main/"
    "data/Merged-update_hourly.csv"
)
PAST_HOURS = 72
FORECAST_HOURS = 24
STRIDE = 6
FLOOD_THRESHOLD_FT = 3.5
FUTURE_COVARIATES = [
    "MEAN_RAIN",
    "WS_S4",
    "GATE_S25A",
    "GATE_S25B",
    "GATE_S25B2",
    "GATE_S26_1",
    "GATE_S26_2",
    "PUMP_S25B",
    "PUMP_S26",
]
WATER_COLUMNS = ["WS_S1", "TWS_S25A", "TWS_S25B", "TWS_S26"]
FEATURE_COLUMNS = FUTURE_COVARIATES + [
    "HWS_S25A",
    "HWS_S25B",
    "HWS_S26",
] + WATER_COLUMNS


@dataclass
class Dataset:
    x_train: np.ndarray
    y_train: np.ndarray
    y_train_ft: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    y_val_ft: np.ndarray
    x_test: np.ndarray
    y_test_ft: np.ndarray
    persistence_test_ft: np.ndarray
    split_rows: tuple[int, int]
    feature_min: np.ndarray
    feature_range: np.ndarray
    target_min: np.ndarray
    target_range: np.ndarray


def download_dataset(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        urlretrieve(DATA_URL, destination)
    return destination


def load_hourly_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, index_col=0)
    missing = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return frame[FEATURE_COLUMNS].fillna(0.0)


def prepare_windows(
    frame: pd.DataFrame,
    stride: int = STRIDE,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
) -> Dataset:
    if stride < 1:
        raise ValueError("stride must be positive")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    if not 0 < validation_fraction < 1 - train_fraction:
        raise ValueError("validation_fraction must leave a non-empty test split")

    values = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    row_count = len(values)
    first_split = int(row_count * train_fraction)
    second_split = int(row_count * (train_fraction + validation_fraction))
    window = PAST_HOURS + FORECAST_HOURS
    if row_count <= window:
        raise ValueError(f"At least {window + 1} hourly rows are required")

    starts = np.arange(0, row_count - window + 1, stride)
    train_starts = starts[starts + window <= first_split]
    val_starts = starts[
        (starts >= first_split) & (starts + window <= second_split)
    ]
    test_starts = starts[starts >= second_split]
    if not len(train_starts) or not len(val_starts) or not len(test_starts):
        raise ValueError("Not enough rows to create all three chronological splits")

    feature_min = values[:first_split].min(axis=0)
    feature_range = values[:first_split].max(axis=0) - feature_min
    feature_range[feature_range == 0] = 1.0
    target_indices = [FEATURE_COLUMNS.index(name) for name in WATER_COLUMNS]
    target_min = values[:first_split, target_indices].min(axis=0)
    target_range = values[:first_split, target_indices].max(axis=0) - target_min
    target_range[target_range == 0] = 1.0
    future_indices = [FEATURE_COLUMNS.index(name) for name in FUTURE_COVARIATES]

    def make_split(starts_for_split: np.ndarray):
        x_rows = []
        y_rows = []
        last_water_rows = []
        for start in starts_for_split:
            past = values[start : start + PAST_HOURS]
            future = values[
                start + PAST_HOURS : start + window, future_indices
            ]
            target = values[
                start + PAST_HOURS : start + window, target_indices
            ]
            past_scaled = (past - feature_min) / feature_range
            future_scaled = (
                future - feature_min[future_indices]
            ) / feature_range[future_indices]
            x_rows.append(
                np.concatenate((past_scaled.reshape(-1), future_scaled.reshape(-1)))
            )
            y_rows.append(target)
            last_water_rows.append(past[-1, target_indices])
        y_ft = np.asarray(y_rows, dtype=np.float32)
        return (
            np.asarray(x_rows, dtype=np.float32),
            ((y_ft - target_min) / target_range).reshape(len(y_ft), -1),
            y_ft,
            np.repeat(
                np.asarray(last_water_rows, dtype=np.float32)[:, None, :],
                FORECAST_HOURS,
                axis=1,
            ),
        )

    x_train, y_train, y_train_ft, _ = make_split(train_starts)
    x_val, y_val, y_val_ft, _ = make_split(val_starts)
    x_test, _, y_test_ft, persistence_test_ft = make_split(test_starts)
    return Dataset(
        x_train=x_train,
        y_train=y_train,
        y_train_ft=y_train_ft,
        x_val=x_val,
        y_val=y_val,
        y_val_ft=y_val_ft,
        x_test=x_test,
        y_test_ft=y_test_ft,
        persistence_test_ft=persistence_test_ft,
        split_rows=(first_split, second_split),
        feature_min=feature_min,
        feature_range=feature_range,
        target_min=target_min,
        target_range=target_range,
    )


def inverse_scale_targets(
    values: np.ndarray, target_min: np.ndarray, target_range: np.ndarray
) -> np.ndarray:
    return values.reshape(-1, FORECAST_HOURS, len(WATER_COLUMNS)) * target_range + target_min
