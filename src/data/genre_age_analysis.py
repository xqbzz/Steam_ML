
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

# Дата, на которую рассчитываем возраст игр.
# Фиксируем её, чтобы результаты можно было воспроизвести.
REFERENCE_DATE = pd.Timestamp("2026-12-20")

AGE_ORDER = [
    "Under 6 months",
    "6-12 months",
    "1-2 years",
    "2-5 years",
    "Over 5 years"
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
            "Positive",
            "Negative",
            "Peak CCU",
            "Genres"
        ],
        low_memory=False
    )

    # Преобразуем даты
    df["Release date"] = pd.to_datetime(
        df["Release date"],
        format="%b %d, %Y",
        errors="coerce"
    )

    # Определяем возраст игры
    df["age_category"] = df["Release date"].apply(
        assign_age_category
    )

    # Исключаем будущие релизы и записи без даты
    df = df.dropna(subset=["age_category", "Genres"]).copy()

    # Дополнительные признаки
    df["popular"] = df["Positive"] > 1000
    df["has_positive"] = df["Positive"] > 0
    df["has_online"] = df["Peak CCU"] > 0

    # Разделяем игры по жанрам.
    # Одна игра может относиться к нескольким жанрам.
    df["Genres"] = df["Genres"].str.split(",")

    df = df.explode("Genres")

    df["Genres"] = df["Genres"].str.strip()

    df = df[df["Genres"] != ""].copy()

    # Группировка по возрасту и жанру
    stats = df.groupby(
        ["age_category", "Genres"]
    ).agg(
        games=("AppID", "count"),
        popular_games=("popular", "sum"),
        games_with_positive=("has_positive", "sum"),
        online_games=("has_online", "sum")
    )

    # Доля популярных игр
    stats["popular_games_percent"] = (
        stats["popular_games"]
        / stats["games"] * 100
    )

    # Доля игр с положительными отзывами
    stats["positive_games_percent"] = (
        stats["games_with_positive"]
        / stats["games"] * 100
    )

    # Доля игр с зарегистрированным онлайном
    stats["online_percent"] = (
        stats["online_games"]
        / stats["games"] * 100
    )

    # Медиана Positive только среди игр с Positive > 0
    positive_medians = (
        df[df["has_positive"]]
        .groupby(["age_category", "Genres"])["Positive"]
        .median()
        .rename("median_positive_with_reviews")
    )

    stats = stats.join(positive_medians)

    # Восстанавливаем порядок возрастных категорий
    stats = stats.reset_index()

    stats["age_category"] = pd.Categorical(
        stats["age_category"],
        categories=AGE_ORDER,
        ordered=True
    )

    stats = stats.sort_values(
        ["age_category", "popular_games_percent"],
        ascending=[True, False]
    )

    # Сохраняем полную таблицу
    full_path = OUTPUT_PATH / "genre_age_statistics.csv"

    stats.to_csv(
        full_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Для сравнения оставляем группы минимум со 100 играми
    reliable_stats = stats[
        stats["games"] >= 100
    ].copy()

    reliable_path = OUTPUT_PATH / "genre_age_reliable.csv"

    reliable_stats.to_csv(
        reliable_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Выводим топ-10 жанров в каждой возрастной категории
    print("\n" + "=" * 100)
    print("GENRE PERFORMANCE BY GAME AGE")
    print("=" * 100)

    for age in AGE_ORDER:

        subset = reliable_stats[
            reliable_stats["age_category"] == age
        ].head(10)

        print(f"\n{'=' * 70}")
        print(f"AGE CATEGORY: {age}")
        print("=" * 70)

        if subset.empty:
            print("No groups with at least 100 games.")
        else:
            columns = [
                "Genres",
                "games",
                "popular_games",
                "popular_games_percent",
                "positive_games_percent",
                "median_positive_with_reviews",
                "online_percent"
            ]

            print(
                subset[columns]
                .round(2)
                .to_string(index=False)
            )

    print("\n" + "=" * 100)
    print("FILES SAVED")
    print("=" * 100)

    print("Full statistics:", full_path)
    print("Reliable statistics:", reliable_path)


if __name__ == "__main__":
    main()
