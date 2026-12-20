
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


def main():

    print("Loading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "AppID",
            "Windows",
            "Mac",
            "Linux",
            "Positive",
            "Negative",
            "Peak CCU"
        ],
        low_memory=False
    )

    # Количество поддерживаемых платформ
    df["platform_count"] = (
        df["Windows"].astype(int)
        + df["Mac"].astype(int)
        + df["Linux"].astype(int)
    )

    # Группы по количеству платформ
    df["platform_category"] = df["platform_count"].map({
        0: "No platforms",
        1: "One platform",
        2: "Two platforms",
        3: "Three platforms"
    })

    # Дополнительные признаки
    df["total_reviews"] = (
        df["Positive"] + df["Negative"]
    )

    df["has_reviews"] = df["total_reviews"] > 0
    df["popular"] = df["Positive"] > 1000
    df["has_online"] = df["Peak CCU"] > 0

    # Анализ по количеству платформ
    platform_stats = df.groupby(
        "platform_category"
    ).agg(
        games=("AppID", "count"),
        mean_positive=("Positive", "mean"),
        median_positive=("Positive", "median"),
        games_with_reviews=("has_reviews", "sum"),
        popular_games=("popular", "sum"),
        online_games=("has_online", "sum"),
        median_peak_ccu=("Peak CCU", "median")
    )

    platform_stats["reviews_percent"] = (
        platform_stats["games_with_reviews"]
        / platform_stats["games"] * 100
    )

    platform_stats["popular_percent"] = (
        platform_stats["popular_games"]
        / platform_stats["games"] * 100
    )

    platform_stats["online_percent"] = (
        platform_stats["online_games"]
        / platform_stats["games"] * 100
    )

    # Медиана Positive только среди игр с отзывами
    review_medians = (
        df[df["has_reviews"]]
        .groupby("platform_category")["Positive"]
        .median()
        .rename("median_positive_with_reviews")
    )

    platform_stats = platform_stats.join(review_medians)

    # Задаём правильный порядок категорий
    order = [
        "No platforms",
        "One platform",
        "Two platforms",
        "Three platforms"
    ]

    platform_stats = platform_stats.reindex(order)

    print("\n" + "=" * 90)
    print("PLATFORM COUNT ANALYSIS")
    print("=" * 90)

    print(platform_stats.round(2).to_string())

    # Анализ комбинаций платформ
    df["platform_combination"] = (
        "Windows: " + df["Windows"].astype(str)
        + " | Mac: " + df["Mac"].astype(str)
        + " | Linux: " + df["Linux"].astype(str)
    )

    combination_stats = df.groupby(
        "platform_combination"
    ).agg(
        games=("AppID", "count"),
        mean_positive=("Positive", "mean"),
        median_positive=("Positive", "median"),
        popular_games=("popular", "sum"),
        online_games=("has_online", "sum")
    )

    combination_stats["popular_percent"] = (
        combination_stats["popular_games"]
        / combination_stats["games"] * 100
    )

    combination_stats["online_percent"] = (
        combination_stats["online_games"]
        / combination_stats["games"] * 100
    )

    combination_stats = combination_stats.sort_values(
        "games",
        ascending=False
    )

    print("\n" + "=" * 90)
    print("PLATFORM COMBINATION ANALYSIS")
    print("=" * 90)

    print(combination_stats.round(2).to_string())

    # Сохраняем результаты
    platform_stats.to_csv(
        OUTPUT_PATH / "platform_statistics.csv",
        encoding="utf-8-sig"
    )

    combination_stats.to_csv(
        OUTPUT_PATH / "platform_combinations.csv",
        encoding="utf-8-sig"
    )

    print("\nStatistics saved in data/outputs/")


if __name__ == "__main__":
    main()
