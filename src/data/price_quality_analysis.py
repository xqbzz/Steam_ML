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


def assign_price_category(price):
    if price == 0:
        return "Free"
    elif price < 5:
        return "Budget"
    elif price < 15:
        return "Mid-range"
    elif price < 30:
        return "Premium"
    return "High-price"


def main():

    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "AppID",
            "Price",
            "Positive",
            "Negative",
            "Peak CCU"
        ],
        low_memory=False
    )

    # Ценовые категории
    df["price_category"] = df["Price"].apply(
        assign_price_category
    )

    # Игры с отзывами
    df["total_reviews"] = (
        df["Positive"] + df["Negative"]
    )

    reviewed = df[df["total_reviews"] > 0].copy()

    # Доля положительных отзывов
    reviewed["positive_ratio"] = (
        reviewed["Positive"] / reviewed["total_reviews"]
    )

    # Игры с зарегистрированным онлайном
    online = df[df["Peak CCU"] > 0].copy()

    # Анализ качества отзывов
    quality_stats = reviewed.groupby(
        "price_category"
    ).agg(
        games_with_reviews=("AppID", "count"),
        mean_positive_ratio=("positive_ratio", "mean"),
        median_positive_ratio=("positive_ratio", "median"),
        median_total_reviews=("total_reviews", "median")
    )

    # Анализ онлайна
    online_stats = online.groupby(
        "price_category"
    ).agg(
        online_games=("AppID", "count"),
        median_peak_ccu=("Peak CCU", "median"),
        q90_peak_ccu=("Peak CCU", lambda x: x.quantile(0.90))
    )

    order = [
        "Free",
        "Budget",
        "Mid-range",
        "Premium",
        "High-price"
    ]

    quality_stats = quality_stats.reindex(order)
    online_stats = online_stats.reindex(order)

    print("\n" + "=" * 70)
    print("PRICE AND REVIEW QUALITY")
    print("=" * 70)

    print(quality_stats.round(4).to_string())

    print("\n" + "=" * 70)
    print("PRICE AND PLAYER ACTIVITY")
    print("=" * 70)

    print(online_stats.round(2).to_string())

    quality_stats.to_csv(
        OUTPUT_PATH / "price_quality.csv",
        encoding="utf-8-sig"
    )

    online_stats.to_csv(
        OUTPUT_PATH / "price_online.csv",
        encoding="utf-8-sig"
    )

    print("\nТаблицы сохранены в data/outputs/")


if __name__ == "__main__":
    main()