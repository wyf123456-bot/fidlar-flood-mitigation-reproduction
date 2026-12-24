"""Run baseline and flood-threshold-aware partial reproduction experiments."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image, ImageDraw, ImageFont

from src.fidlar_core import (
    DATA_URL,
    FLOOD_THRESHOLD_FT,
    WATER_COLUMNS,
    download_dataset,
    inverse_scale_targets,
    load_hourly_frame,
    prepare_windows,
)


class Evaluator(nn.Module):
    def __init__(self, input_size: int, output_size: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, output_size),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    true_flat = y_true.reshape(-1)
    pred_flat = y_pred.reshape(-1)
    actual_flood = true_flat > FLOOD_THRESHOLD_FT
    predicted_flood = pred_flat > FLOOD_THRESHOLD_FT
    true_positive = int(np.count_nonzero(actual_flood & predicted_flood))
    false_positive = int(np.count_nonzero(~actual_flood & predicted_flood))
    false_negative = int(np.count_nonzero(actual_flood & ~predicted_flood))
    event_count = int(np.count_nonzero(actual_flood))
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(event_count, 1)
    return {
        "mae_ft": float(np.mean(np.abs(true_flat - pred_flat))),
        "rmse_ft": float(np.sqrt(np.mean((true_flat - pred_flat) ** 2))),
        "flood_events": event_count,
        "flood_recall": recall,
        "flood_precision": precision,
        "flood_f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "false_alarm_points": false_positive,
    }


def train_model(
    dataset,
    loss_name: str,
    epochs: int,
    batch_size: int,
    threshold_weight: float,
    seed: int,
) -> tuple[Evaluator, list[dict]]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")
    model = Evaluator(dataset.x_train.shape[1], dataset.y_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    x_train = torch.from_numpy(dataset.x_train)
    y_train = torch.from_numpy(dataset.y_train.astype(np.float32))
    y_train_ft = torch.from_numpy(dataset.y_train_ft.reshape(len(dataset.y_train), -1))
    flood_weights = 1.0 + threshold_weight * (
        y_train_ft > FLOOD_THRESHOLD_FT
    ).float()
    x_val = torch.from_numpy(dataset.x_val)
    y_val = torch.from_numpy(dataset.y_val.astype(np.float32))
    history = []
    best_val = float("inf")
    best_state = None

    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(len(x_train))
        total_loss = 0.0
        total_items = 0
        for batch_indices in permutation.split(batch_size):
            batch_x = x_train[batch_indices].to(device)
            batch_y = y_train[batch_indices].to(device)
            prediction = model(batch_x)
            error = (prediction - batch_y) ** 2
            if loss_name == "threshold_weighted":
                weights = flood_weights[batch_indices].to(device)
                loss = (error * weights).sum() / weights.sum()
            else:
                loss = error.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_indices)
            total_items += len(batch_indices)

        model.eval()
        with torch.no_grad():
            val_prediction = model(x_val)
            val_error = (val_prediction - y_val) ** 2
            if loss_name == "threshold_weighted":
                val_weights = 1.0 + threshold_weight * (
                    torch.from_numpy(
                        (dataset.y_val_ft.reshape(len(dataset.y_val), -1) > FLOOD_THRESHOLD_FT).astype(
                            np.float32
                        )
                    )
                )
                val_loss = float((val_error * val_weights).sum() / val_weights.sum())
            else:
                val_loss = float(val_error.mean())
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": total_loss / max(total_items, 1),
                "validation_loss": val_loss,
            }
        )
        if val_loss < best_val:
            best_val = val_loss
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint")
    model.load_state_dict(best_state)
    return model, history


def plot_results(metrics: dict, histories: dict, output_path: Path) -> None:
    names = list(metrics)
    labels = ["Persistence", "MLP-MSE", "MLP-risk"]
    colors = ["#4C78A8", "#F2A541"]
    image = Image.new("RGB", (1280, 560), "white")
    draw = ImageDraw.Draw(image)
    font = load_chart_font(18)
    title_font = load_chart_font(24)
    draw.text((40, 24), "Water-level prediction and flood-event metrics", fill="#202124", font=title_font)
    panels = [
        (40, 100, 600, 500, "Error (ft)", ("mae_ft", "rmse_ft"), ("MAE", "RMSE")),
        (
            680,
            100,
            1240,
            500,
            "Flood threshold classification",
            ("flood_recall", "flood_precision"),
            ("Recall", "Precision"),
        ),
    ]
    for left, top, right, bottom, heading, keys, series_labels in panels:
        draw.text((left, top - 32), heading, fill="#202124", font=font)
        plot_top, plot_bottom = top + 20, bottom - 80
        plot_height = plot_bottom - plot_top
        if keys[0] == "flood_recall":
            max_value = 1.0
        else:
            max_value = max(metrics[name][key] for name in names for key in keys)
            max_value = max(max_value * 1.15, 0.01)
        for tick in range(5):
            y = plot_bottom - int(plot_height * tick / 4)
            draw.line((left + 48, y, right - 10, y), fill="#E5E7EB", width=1)
            draw.text(
                (left + 4, y - 7),
                f"{max_value * tick / 4:.2f}",
                fill="#555555",
                font=font,
            )
        group_width = (right - left - 80) / len(names)
        bar_width = min(42, group_width / 3)
        for group_index, name in enumerate(names):
            center = left + 60 + group_width * (group_index + 0.5)
            for series_index, key in enumerate(keys):
                value = metrics[name][key]
                height = int(plot_height * value / max_value)
                x0 = int(center + (series_index - 0.5) * (bar_width + 4))
                draw.rectangle(
                    (x0, plot_bottom - height, x0 + int(bar_width), plot_bottom),
                    fill=colors[series_index],
                )
            text_box = draw.textbbox((0, 0), labels[group_index], font=font)
            label_width = text_box[2] - text_box[0]
            draw.text(
                (int(center - label_width / 2), plot_bottom + 12),
                labels[group_index],
                fill="#202124",
                font=font,
            )
        legend_y = bottom - 28
        for series_index, label in enumerate(series_labels):
            legend_x = left + 80 + series_index * 155
            draw.rectangle(
                (legend_x, legend_y, legend_x + 16, legend_y + 16),
                fill=colors[series_index],
            )
            draw.text((legend_x + 23, legend_y - 1), label, fill="#202124", font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)

    curve_path = output_path.with_name("training_curve.png")
    curve = Image.new("RGB", (960, 520), "white")
    curve_draw = ImageDraw.Draw(curve)
    curve_draw.text((35, 20), "Validation loss by epoch", fill="#202124", font=title_font)
    left, top, right, bottom = 90, 90, 920, 365
    all_losses = [
        row["validation_loss"] for history in histories.values() for row in history
    ]
    max_loss = max(max(all_losses) * 1.1, 0.01)
    for tick in range(5):
        y = bottom - int((bottom - top) * tick / 4)
        curve_draw.line((left, y, right, y), fill="#E5E7EB", width=1)
        curve_draw.text(
            (12, y - 8), f"{max_loss * tick / 4:.3f}", fill="#555555", font=font
        )
    max_epoch = max(len(history) for history in histories.values())
    end_x = left + (right - left)
    curve_draw.line((left, bottom, left, bottom + 6), fill="#555555", width=1)
    curve_draw.line((end_x, bottom, end_x, bottom + 6), fill="#555555", width=1)
    curve_draw.text((left - 3, bottom + 9), "1", fill="#202124", font=font)
    curve_draw.text((end_x - 20, bottom + 9), str(max_epoch), fill="#202124", font=font)
    for line_index, (label, history) in enumerate(histories.items()):
        points = []
        for row in history:
            x = left + int((right - left) * (row["epoch"] - 1) / max(max_epoch - 1, 1))
            y = bottom - int(
                (bottom - top) * row["validation_loss"] / max_loss
            )
            points.append((x, y))
        if len(points) > 1:
            curve_draw.line(points, fill=("#4C78A8", "#E45756")[line_index], width=3)
        for point in points:
            curve_draw.ellipse(
                (point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3),
                fill=("#4C78A8", "#E45756")[line_index],
            )
        legend_x = left + line_index * 260
        curve_draw.line((legend_x, 470, legend_x + 35, 470), fill=("#4C78A8", "#E45756")[line_index], width=3)
        curve_draw.text((legend_x + 45, 461), label, fill="#202124", font=font)
    curve_draw.text((470, bottom + 35), "Epoch", fill="#202124", font=font)
    curve.save(curve_path)


def load_chart_font(size: int):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/Merged-update_hourly.csv"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threshold-weight", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_path = download_dataset(args.data)
    frame = load_hourly_frame(dataset_path)
    dataset = prepare_windows(frame)
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    metrics = {
        "Persistence": calculate_metrics(
            dataset.y_test_ft, dataset.persistence_test_ft
        )
    }
    histories = {}
    model_specs = [
        ("MLP-MSE", "mse"),
        ("MLP-Flood-weighted", "threshold_weighted"),
    ]
    for label, loss_name in model_specs:
        started = time.perf_counter()
        model, history = train_model(
            dataset,
            loss_name=loss_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            threshold_weight=args.threshold_weight,
            seed=args.seed,
        )
        elapsed = time.perf_counter() - started
        with torch.no_grad():
            prediction_scaled = model(torch.from_numpy(dataset.x_test)).numpy()
        prediction_ft = inverse_scale_targets(
            prediction_scaled, dataset.target_min, dataset.target_range
        )
        metrics[label] = calculate_metrics(dataset.y_test_ft, prediction_ft)
        metrics[label]["training_seconds"] = elapsed
        histories[label] = history

    summary = {
        "paper": "FIDLAr: Forecast-Informed Deep Learning Architecture for Flood Mitigation",
        "dataset_url": DATA_URL,
        "data_rows": len(frame),
        "data_start": str(frame.index[0]),
        "data_end": str(frame.index[-1]),
        "features": len(frame.columns),
        "past_hours": 72,
        "forecast_hours": 24,
        "window_stride_hours": 6,
        "split_rows": list(dataset.split_rows),
        "train_windows": len(dataset.x_train),
        "validation_windows": len(dataset.x_val),
        "test_windows": len(dataset.x_test),
        "input_feature_count": len(frame.columns),
        "future_covariates": [
            "MEAN_RAIN",
            "WS_S4",
            "gate controls (5)",
            "pump controls (2)",
        ],
        "target_columns": WATER_COLUMNS,
        "flood_threshold_ft": FLOOD_THRESHOLD_FT,
        "threshold_loss_weight": args.threshold_weight,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "device": "CPU",
        "missing_values": "filled with 0.0 to match the public preprocessing",
        "models": metrics,
        "validation_histories": histories,
    }
    (results_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    flat_rows = [
        {"model": model_name, **values}
        for model_name, values in metrics.items()
    ]
    pd.DataFrame(flat_rows).to_csv(results_dir / "metrics.csv", index=False)
    plot_results(metrics, histories, results_dir / "comparison.png")
    print(json.dumps({key: value for key, value in summary.items() if key != "validation_histories"}, indent=2))


if __name__ == "__main__":
    main()
