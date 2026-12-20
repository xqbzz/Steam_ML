
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "games"
    / "games.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "outputs"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Фиксированная дата анализа
REFERENCE_DATE = pd.Timestamp("2026-12-20")


def assign_age_category(months):
    if months < 6:
        return "Under 6 months"
    elif months < 12:
        return "6-12 months"
    elif months < 24:
        return "1-2 years"
    elif months < 60:
        return "2-5 years"
    return "Over 5 years"


def main():

    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "AppID",
            "Name",
            "Release date",
            "Positive",
            "Negative",
            "Peak CCU"
        ],
        low_memory=False
    )

    df["Release date"] = pd.to_datetime(
        df["Release date"],
        format="%b %d, %Y",
        errors="coerce"
    )

    df = df.dropna(subset=["Release date"]).copy()

    # Убираем будущие релизы
    df = df[df["Release date"] <= REFERENCE_DATE].copy()

    # Возраст игры в месяцах
    df["age_months"] = (
        (REFERENCE_DATE - df["Release date"]).dt.days / 30.4375
    )

    df["age_category"] = df["age_months"].apply(
        assign_age_category
    )

    df["has_reviews"] = (
        df["Positive"] + df["Negative"]
    ) > 0

    df["popular"] = df["Positive"] > 1000

    df["has_online"] = df["Peak CCU"] > 0

    stats = df.groupby("age_category").agg(
        games=("AppID", "count"),
        mean_positive=("Positive", "mean"),
        median_positive=("Positive", "median"),
        q90_positive=("Positive", lambda x: x.quantile(0.90)),
        games_with_reviews=("has_reviews", "sum"),
        popular_games=("popular", "sum"),
        games_with_online=("has_online", "sum")
    )

    stats["reviews_percent"] = (
        stats["games_with_reviews"] / stats["games"] * 100
    )

    stats["popular_percent"] = (
        stats["popular_games"] / stats["games"] * 100
    )

    stats["online_percent"] = (
        stats["games_with_online"] / stats["games"] * 100
    )

    # Медиана отзывов среди игр с отзывами
    review_medians = (
        df[df["has_reviews"]]
        .groupby("age_category")["Positive"]
        .median()
        .rename("median_positive_with_reviews")
    )

    stats = stats.join(review_medians)

    order = [
        "Under 6 months",
        "6-12 months",
        "1-2 years",
        "2-5 years",
        "Over 5 years"
    ]

    stats = stats.reindex(order)

    print("\n" + "=" * 85)
    print("GAME AGE ANALYSIS")
    print("=" * 85)

    print(stats.round(2).to_string())

    result_path = OUTPUT_PATH / "age_statistics.csv"

    stats.to_csv(
        result_path,
        encoding="utf-8-sig"
    )

    print("\nStatistics saved:", result_path)


if __name__ == "__main__":
    main()
