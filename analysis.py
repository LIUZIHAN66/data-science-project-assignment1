"""Analyze historical King County home sale prices from CISC7204 Assignment 1."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


DATA_URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/"
    "IBMDeveloperSkillsNetwork-DA0101EN-SkillsNetwork/labs/FinalModule_Coursera/"
    "data/kc_house_data_NaN.csv"
)
FEATURES = [
    "floors", "waterfront", "lat", "bedrooms", "sqft_basement", "view",
    "bathrooms", "sqft_living15", "sqft_above", "grade", "sqft_living",
]
AREA_LABELS = ["Under 1,000", "1,000–1,499", "1,500–1,999", "2,000–2,999", "3,000 or more"]
NAVY = "#203e59"
BLUE = "#547a9e"
TEAL = "#087769"


def load_sales(path):
    columns = ["date", "price", *FEATURES]
    if path is not None:
        sales = pd.read_csv(path, usecols=columns)
    else:
        with urlopen(DATA_URL, timeout=45) as response:
            sales = pd.read_csv(BytesIO(response.read()), usecols=columns)
    sales["date"] = pd.to_datetime(sales["date"], format="%Y%m%dT%H%M%S")
    if sales["price"].isna().any() or (sales["price"] <= 0).any():
        raise ValueError("The sale price column must contain positive values for every row.")
    return sales


def evaluate_models(sales):
    x_train, x_test, y_train, y_test = train_test_split(
        sales[FEATURES], sales["price"], test_size=0.15, random_state=1,
    )
    models = [
        ("Living area only", ["sqft_living"], make_pipeline(SimpleImputer(), LinearRegression())),
        ("Linear ridge", FEATURES, make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=0.1))),
        (
            "Quadratic ridge", FEATURES,
            make_pipeline(
                SimpleImputer(), StandardScaler(),
                PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=0.1),
            ),
        ),
    ]
    metrics = []
    for name, columns, model in models:
        model.fit(x_train[columns], y_train)
        predicted = model.predict(x_test[columns])
        metrics.append({
            "model": name,
            "test_r2": r2_score(y_test, predicted),
            "test_mae_usd": mean_absolute_error(y_test, predicted),
        })
    return metrics, len(y_train), len(y_test)


def plot_sale_prices(summary, path):
    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    medians = summary["median_price_usd"]
    bars = ax.bar(summary.index, medians, color=BLUE, width=0.62)
    labels = [f"${price / 1000:,.0f}k" for price in medians]
    ax.bar_label(bars, labels=labels, color=NAVY, padding=4, fontweight="bold")
    ax.set(
        title="Median sale price by living area",
        xlabel="Living area (square feet)", ylabel="Median sale price (USD)",
        ylim=(0, medians.max() * 1.18),
    )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value / 1000:,.0f}k"))
    ax.grid(axis="y", color="#dbe4ec")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def plot_model_scores(metrics, path):
    fig, ax = plt.subplots(figsize=(8.5, 3.7), layout="constrained")
    labels = [row["model"] for row in metrics]
    scores = [row["test_r2"] for row in metrics]
    bars = ax.barh(labels, scores, color=[BLUE, BLUE, TEAL], height=0.53)
    ax.bar_label(bars, fmt="%.3f", color=NAVY, padding=5, fontweight="bold")
    ax.invert_yaxis()
    ax.set(title="House-price model performance", xlabel="R² on the held-out sales", xlim=(0, 1))
    ax.grid(axis="x", color="#dbe4ec")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Local copy of the course CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    sales = load_sales(args.data)
    metrics, train_count, test_count = evaluate_models(sales)

    size_groups = pd.cut(
        sales["sqft_living"], bins=[0, 1000, 1500, 2000, 3000, float("inf")],
        labels=AREA_LABELS, right=False,
    )
    price_summary = sales["price"].groupby(size_groups, observed=True).agg(
        sale_count="size", median_price_usd="median",
    )
    reported = {
        "sales": len(sales),
        "date_range": [str(sales["date"].min().date()), str(sales["date"].max().date())],
        "train_sales": train_count,
        "test_sales": test_count,
        "models": metrics,
        "living_area_groups": price_summary.rename_axis("living_area_sq_ft").reset_index().to_dict("records"),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_sale_prices(price_summary, args.output_dir / "price-by-living-area.png")
    plot_model_scores(metrics, args.output_dir / "model-comparison.png")
    summary = json.dumps(reported, indent=2, ensure_ascii=False) + "\n"
    (args.output_dir / "summary.json").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
