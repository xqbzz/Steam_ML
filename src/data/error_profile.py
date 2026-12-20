
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "outputs"
    / "classification_predictions.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"

REFERENCE_DATE = pd.Timestamp("2026-12-20")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD PREDICTIONS
# ============================================================

print("Loading classification predictions...")

df = pd.read_csv(INPUT_PATH)

df["Release date"] = pd.to_datetime(df["Release date"])
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

print(f"Loaded predictions: {len(df):,}")


# ============================================================
# 2. METRICS FUNCTION
# ============================================================

def calculate_metrics(data, group_name):
    actual = data["actual_popular"]
    predicted = data["predicted_popular"]

    tp = ((actual == 1) & (predicted == 1)).sum()
    fp = ((actual == 0) & (predicted == 1)).sum()
    fn = ((actual == 1) & (predicted == 0)).sum()

    actual_positive = actual.sum()
    predicted_positive = predicted.sum()

    precision = (
        tp / predicted_positive
        if predicted_positive > 0 else np.nan
    )

    recall = (
        tp / actual_positive
        if actual_positive > 0 else np.nan
    )

    return {
        "group": group_name,
        "games": len(data),
        "actual_popular": actual_positive,
        "predicted_popular": predicted_positive,
        "actual_popular_percent": actual.mean() * 100,
        "predicted_popular_percent": predicted.mean() * 100,
        "precision": precision,
        "recall": recall,
        "false_positives": fp,
        "false_negatives": fn,
    }


def analyze_groups(data, group_column, min_games=100):
    rows = []

    for group_name, group_data in data.groupby(
        group_column,
        observed=True
    ):
        if len(group_data) < min_games:
            continue

        rows.append(
            calculate_metrics(group_data, group_name)
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            "games",
            ascending=False
        )

    return result


# ============================================================
# 3. GAME AGE ANALYSIS
# ============================================================

print("\nPreparing game age groups...")

age_days = (
    REFERENCE_DATE - df["Release date"]
).dt.days

df["age_group"] = pd.cut(
    age_days,
    bins=[-1, 183, 365, 730, 1825, np.inf],
    labels=[
        "Under 6 months",
        "6-12 months",
        "1-2 years",
        "2-5 years",
        "Over 5 years",
    ]
)

age_stats = analyze_groups(
    df,
    "age_group",
    min_games=100
)

print("\n" + "=" * 85)
print("ERROR PROFILE BY GAME AGE")
print("=" * 85)

print(age_stats.round(3).to_string(index=False))

age_stats.to_csv(
    OUTPUT_DIR / "error_profile_by_age.csv",
    index=False
)


# ============================================================
# 4. PRICE ANALYSIS
# ============================================================

print("\nPreparing price groups...")

df["price_group"] = pd.cut(
    df["Price"],
    bins=[
        -0.01,
        0,
        5,
        15,
        30,
        np.inf
    ],
    labels=[
        "Free",
        "Budget (0.01-5)",
        "Mid-range (5-15)",
        "Premium (15-30)",
        "High-price (30+)",
    ]
)

price_stats = analyze_groups(
    df,
    "price_group",
    min_games=100
)

print("\n" + "=" * 85)
print("ERROR PROFILE BY PRICE")
print("=" * 85)

print(price_stats.round(3).to_string(index=False))

price_stats.to_csv(
    OUTPUT_DIR / "error_profile_by_price.csv",
    index=False
)


# ============================================================
# 5. GENRE ANALYSIS
# ============================================================

print("\nPreparing genre groups...")

genre_df = df[
    ["Genres", "actual_popular", "predicted_popular"]
].copy()

genre_df["Genres"] = genre_df["Genres"].fillna(
    "Unknown genre"
)

genre_df["Genres"] = genre_df["Genres"].apply(
    lambda value: [
        genre.strip()
        for genre in str(value).split(",")
        if genre.strip()
    ] or ["Unknown genre"]
)

genre_df = genre_df.explode("Genres")

genre_stats = analyze_groups(
    genre_df,
    "Genres",
    min_games=100
)

genre_stats = genre_stats.rename(
    columns={"group": "genre"}
)

print("\n" + "=" * 85)
print("ERROR PROFILE BY GENRE")
print("=" * 85)

print(
    genre_stats.sort_values(
        "recall",
        ascending=True
    ).round(3).to_string(index=False)
)

genre_stats.to_csv(
    OUTPUT_DIR / "error_profile_by_genre.csv",
    index=False
)


# ============================================================
# 6. OVERALL SUMMARY
# ============================================================

overall = calculate_metrics(df, "ALL TEST GAMES")

print("\n" + "=" * 85)
print("OVERALL TEST METRICS")
print("=" * 85)

for key, value in overall.items():
    print(f"{key}: {value}")


# ============================================================
# 7. FINAL REPORT
# ============================================================

print("\n" + "=" * 85)
print("ERROR PROFILE ANALYSIS COMPLETED")
print("=" * 85)

print("Saved files:")
print("- error_profile_by_age.csv")
print("- error_profile_by_price.csv")
print("- error_profile_by_genre.csv")
