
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

REFERENCE_DATE = pd.Timestamp("2026-12-20")

AGE_ORDER = [
    "Under 6 months",
    "6-12 months",
    "1-2 years",
    "2-5 years",
    "Over 5 years"
]

PLATFORM_ORDER = [
    "One platform",
    "Two platforms",
    "Three platforms"
]


def assign_age_category(release_date):

    if pd.isna(release_date):
        return None

    if release_date > REFERENCE_DATE:
        return None

    if release_date >= REFERENCE_DATE - pd.DateOffset(months=6):
        return "Under 6 months"

    elif release_date >= REFERENCE_DATE - pd.DateOffset(months=12):
        return "6-12 months"

    elif release_date >= REFERENCE_DATE - pd.DateOffset(years=2):
        return "1-2 years"

    elif release_date >= REFERENCE_DATE - pd.DateOffset(years=5):
        return "2-5 years"

    return "Over 5 years"


def main():

    print("Loading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "AppID",
            "Release date",
            "Windows",
            "Mac",
            "Linux",
            "Positive",
            "Negative",
            "Peak CCU"
        ],
        low_memory=False
    )

    # Обрабатываем даты
    df["Release date"] = pd.to_datetime(
        df["Release date"],
        format="%b %d, %Y",
        errors="coerce"
    )

    df["age_category"] = df["Release date"].apply(
        assign_age_category
    )

    # Исключаем будущие релизы и пропущенные даты
    df = df.dropna(subset=["age_category"]).copy()

    # Количество платформ
    df["platform_count"] = (
        df["Windows"].astype(int)
        + df["Mac"].astype(int)
        + df["Linux"].astype(int)
    )

    df["platform_category"] = df["platform_count"].map({
        0: "No platforms",
        1: "One platform",
        2: "Two platforms",
        3: "Three platforms"
    })

    # Исключаем 0 платформ
    df = df[df["platform_count"] > 0].copy()

    # Дополнительные признаки
    df["has_reviews"] = (
        df["Positive"] + df["Negative"]
    ) > 0

    df["popular"] = df["Positive"] > 1000

    df["has_online"] = df["Peak CCU"] > 0

    # Группировка по возрасту и количеству платформ
    stats = df.groupby(
        ["age_category", "platform_category"]
    ).agg(
        games=("AppID", "count"),
        games_with_reviews=("has_reviews", "sum"),
        popular_games=("popular", "sum"),
        online_games=("has_online", "sum")
    )

    # Процентные показатели
    stats["reviews_percent"] = (
        stats["games_with_reviews"]
        / stats["games"] * 100
    )

    stats["popular_percent"] = (
        stats["popular_games"]
        / stats["games"] * 100
    )

    stats["online_percent"] = (
        stats["online_games"]
        / stats["games"] * 100
    )

    # Медиана Positive только среди игр с отзывами
    review_medians = (
        df[df["has_reviews"]]
        .groupby(
            ["age_category", "platform_category"]
        )["Positive"]
        .median()
        .rename("median_positive_with_reviews")
    )

    stats = stats.join(review_medians)

    # Восстанавливаем порядок категорий
    stats = stats.reset_index()

    stats["age_category"] = pd.Categorical(
        stats["age_category"],
        categories=AGE_ORDER,
        ordered=True
    )

    stats["platform_category"] = pd.Categorical(
        stats["platform_category"],
        categories=PLATFORM_ORDER,
        ordered=True
    )

    stats = stats.sort_values(
        ["age_category", "platform_category"]
    )

    # Полная таблица
    full_path = OUTPUT_PATH / "platform_age_statistics.csv"

    stats.to_csv(
        full_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Выводим таблицу
    print("\n" + "=" * 100)
    print("PLATFORM PERFORMANCE BY GAME AGE")
    print("=" * 100)

    print(
        stats.round(2).to_string(index=False)
    )

    # Сравнение трёх платформ с одной платформой
    comparison = stats.pivot(
        index="age_category",
        columns="platform_category",
        values="popular_percent"
    )

    comparison["three_vs_one_difference"] = (
        comparison["Three platforms"]
        - comparison["One platform"]
    )

    print("\n" + "=" * 100)
    print("POPULARITY DIFFERENCE: THREE PLATFORMS VS ONE")
    print("=" * 100)

    print(comparison.round(2).to_string())

    comparison.to_csv(
        OUTPUT_PATH / "platform_age_comparison.csv",
        encoding="utf-8-sig"
    )

    print("\nStatistics saved in data/outputs/")


if __name__ == "__main__":
    main()
