
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EXPECTED_ROWS = 12000
EXPECTED_IDS = [
    f"TE-{i:06d}" for i in range(1, EXPECTED_ROWS + 1)
]

EXPECTED_DATES = pd.date_range(
    "2025-12-01", "2025-12-31", freq="D"
)

EXPECTED_PICKUP = "Lexington"
EXPECTED_DELIVERY = "Fort Wayne"
EXPECTED_DISTANCE = 360.0
EXPECTED_EQUIPMENT = "Dry Van"
EXPECTED_WEIGHT = 32000.0


def fail(message):
    raise SystemExit(f"ERROR: {message}")


def read_csv(path):
    path = Path(path)

    if not path.exists():
        fail(f"File not found: {path}")

    return pd.read_csv(path)


def numeric_series(series, name):
    values = pd.to_numeric(series, errors="coerce")

    if values.isna().any():
        fail(f"{name} contains missing or non-numeric values.")

    if not np.isfinite(values).all():
        fail(f"{name} contains non-finite values.")

    return values


def validate_predictions(path):
    df = read_csv(path)

    expected_columns = ["load_id", "predicted_rate"]

    if list(df.columns) != expected_columns:
        fail("Predictions must contain exactly load_id,predicted_rate.")

    if len(df) != EXPECTED_ROWS:
        fail(f"Expected 12,000 rows, found {len(df)}.")

    if df["load_id"].astype(str).tolist() != EXPECTED_IDS:
        fail("Prediction load IDs do not match the expected IDs.")

    rates = numeric_series(df["predicted_rate"], "predicted_rate")

    if (rates <= 0).any():
        fail("Predicted rates must be positive.")

    print("Validated 12,000 final predictions.")
    return df


def validate_december(path):
    df = read_csv(path)

    expected_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]

    if list(df.columns) != expected_columns:
        fail("December file has incorrect columns or column order.")

    if len(df) != 31:
        fail("December predictions must contain exactly 31 rows.")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    if df["date"].isna().any():
        fail("December file contains invalid dates.")

    if sorted(df["date"].tolist()) != list(EXPECTED_DATES):
        fail("December dates must cover December 1–31, 2025.")

    if not (df["pickup"] == EXPECTED_PICKUP).all():
        fail("Incorrect December pickup location.")

    if not (df["delivery"] == EXPECTED_DELIVERY).all():
        fail("Incorrect December delivery location.")

    if not np.allclose(
        numeric_series(df["distance"], "distance"),
        EXPECTED_DISTANCE
    ):
        fail("Incorrect December distance.")

    if not (df["equipment"] == EXPECTED_EQUIPMENT).all():
        fail("Incorrect December equipment.")

    if not np.allclose(
        numeric_series(df["weight"], "weight"),
        EXPECTED_WEIGHT
    ):
        fail("Incorrect December weight.")

    rates = numeric_series(df["predicted_rate"], "predicted_rate")

    if (rates <= 0).any():
        fail("December predicted rates must be positive.")

    print("Validated 31 fixed December predictions.")
    return df


def save_december_chart(df, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))

    plt.plot(
        df["date"],
        df["predicted_rate"],
        marker="o",
        linewidth=2
    )

    plt.title("December 2025 Freight Rate Predictions")
    plt.xlabel("Date")
    plt.ylabel("Predicted Freight Rate")
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    chart_path = output_dir / "candidate_december.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()

    print(f"Created chart: {chart_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--predictions", required=True)
    parser.add_argument("--december-predictions", required=True)
    parser.add_argument(
        "--output-dir",
        default="scorer_results"
    )

    args = parser.parse_args()

    validate_predictions(args.predictions)

    december_df = validate_december(
        args.december_predictions
    )

    save_december_chart(december_df, args.output_dir)

    print("Scoring completed successfully!")


if __name__ == "__main__":
    main()
