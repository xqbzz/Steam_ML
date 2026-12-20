
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "outputs"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "AppID",
            "Genres",
            "Positive",
            "Negative",
            "Peak CCU",
            "Price"
        ],
        low_memory=False
    )

    # Разделяем игры по жанрам
    genres = (
        df.dropna(subset=["Genres"])
        .assign(Genres=lambda x: x["Genres"].str.split(","))
        .explode("Genres")
    )

    genres["Genres"] = genres["Genres"].str.strip()

    # Отдельная выборка для отзывов
    reviews = genres[genres["Positive"] > 0]

    # Отдельная выборка для онлайна
    online = genres[genres["Peak CCU"] > 0]

    # Основная статистика жанров
    stats = genres.groupby("Genres").agg(
        games=("AppID", "nunique"),
        zero_positive_games=("Positive", lambda x: (x == 0).sum()),
        online_games=("Peak CCU", lambda x: (x > 0).sum()),
        mean_price=("Price", "mean")
    )

    # Статистика отзывов
    review_stats = reviews.groupby("Genres")["Positive"].agg(
        median_positive="median",
        q75_positive=lambda x: x.quantile(0.75),
        q90_positive=lambda x: x.quantile(0.90),
        mean_positive="mean"
    )

    # Доля популярных игр среди всех игр жанра
    popular_share = (
        genres.assign(popular=genres["Positive"] > 1000)
        .groupby("Genres")["popular"]
        .mean()
        .mul(100)
        .rename("popular_games_percent")
    )

    # Статистика онлайн-аудитории
    online_stats = online.groupby("Genres")["Peak CCU"].agg(
        median_peak_ccu="median",
        q75_peak_ccu=lambda x: x.quantile(0.75),
        q90_peak_ccu=lambda x: x.quantile(0.90),
        mean_peak_ccu="mean"
    )

    # Объединяем таблицы
    stats = stats.join(review_stats)
    stats = stats.join(popular_share)
    stats = stats.join(online_stats)

    stats = stats[stats["games"] >= 100]

    stats = stats.sort_values(
        "popular_games_percent",
        ascending=False
    )

    print("\n" + "=" * 70)
    print("GENRE ANALYSIS V2")
    print("=" * 70)

    print(
        stats.head(20).round(2).to_string()
    )

    print("\n" + "=" * 70)
    print("TOP GENRES BY 90TH PERCENTILE OF POSITIVE REVIEWS")
    print("=" * 70)

    print(
        stats.sort_values(
            "q90_positive",
            ascending=False
        ).head(15).round(2).to_string()
    )

    print("\n" + "=" * 70)
    print("TOP GENRES BY 90TH PERCENTILE OF PEAK CCU")
    print("=" * 70)

    print(
        stats.sort_values(
            "q90_peak_ccu",
            ascending=False
        ).head(15).round(2).to_string()
    )

    result_path = OUTPUT_PATH / "genre_statistics_v2.csv"

    stats.to_csv(
        result_path,
        encoding="utf-8-sig"
    )

    print("\nРезультат сохранён:", result_path)


if __name__ == "__main__":
    main()
