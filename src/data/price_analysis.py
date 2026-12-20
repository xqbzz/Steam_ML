
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "outputs"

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
            "Peak CCU",
            "Estimated owners",
            "Uses AI"
        ],
        low_memory=False
    )

    df["price_category"] = df["Price"].apply(
        assign_price_category
    )

    df["has_reviews"] = df["Positive"] > 0

    df["popular"] = df["Positive"] > 1000

    # Общая статистика
    stats = df.groupby("price_category").agg(
        games=("AppID", "count"),
        mean_positive=("Positive", "mean"),
        median_positive_all=("Positive", "median"),
        median_peak_ccu=("Peak CCU", "median"),
        mean_price=("Price", "mean"),
        popular_games=("popular", "sum"),
        games_with_reviews=("has_reviews", "sum")
    )

    stats["popular_percent"] = (
        stats["popular_games"] / stats["games"] * 100
    )

    stats["reviews_percent"] = (
        stats["games_with_reviews"] / stats["games"] * 100
    )

    # Медиана отзывов только среди игр с отзывами
    review_stats = (
        df[df["has_reviews"]]
        .groupby("price_category")["Positive"]
        .median()
        .rename("median_positive_with_reviews")
    )

    stats = stats.join(review_stats)

    # Сортируем категории в логическом порядке
    order = [
        "Free",
        "Budget",
        "Mid-range",
        "Premium",
        "High-price"
    ]

    stats = stats.reindex(order)

    print("\n" + "=" * 70)
    print("PRICE CATEGORY ANALYSIS")
    print("=" * 70)

    print(stats.round(2).to_string())

    # Корреляция цены и отзывов
    print("\n" + "=" * 70)
    print("PRICE AND POSITIVE REVIEWS CORRELATION")
    print("=" * 70)

    print(
        df[["Price", "Positive"]]
        .corr(method="spearman")
        .round(4)
    )

    # Сохраняем результат
    result_path = OUTPUT_PATH / "price_statistics.csv"

    stats.to_csv(
        result_path,
        encoding="utf-8-sig"
    )

    print("\nТаблица сохранена:", result_path)


if __name__ == "__main__":
    main()
