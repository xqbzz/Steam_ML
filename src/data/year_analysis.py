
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
            "Name",
            "Release date",
            "Positive",
            "Negative",
            "Peak CCU"
        ],
        low_memory=False
    )

    # Преобразуем дату выпуска
    df["Release date"] = pd.to_datetime(
        df["Release date"],
        format="%b %d, %Y",
        errors="coerce"
    )

    # Извлекаем год
    df["release_year"] = df["Release date"].dt.year

    # Исключаем записи без даты выпуска
    df = df.dropna(subset=["release_year"]).copy()

    df["release_year"] = df["release_year"].astype(int)

    # Дополнительные признаки
    df["has_reviews"] = (
        df["Positive"] + df["Negative"]
    ) > 0

    df["popular"] = df["Positive"] > 1000

    df["has_online"] = df["Peak CCU"] > 0

    # Группировка по годам
    yearly_stats = df.groupby("release_year").agg(
        games=("AppID", "count"),

        mean_positive=("Positive", "mean"),
        median_positive=("Positive", "median"),
        q90_positive=("Positive", lambda x: x.quantile(0.90)),

        games_with_reviews=("has_reviews", "sum"),
        popular_games=("popular", "sum"),

        games_with_online=("has_online", "sum"),

        median_peak_ccu=("Peak CCU", "median")
    )

    # Проценты
    yearly_stats["reviews_percent"] = (
        yearly_stats["games_with_reviews"]
        / yearly_stats["games"] * 100
    )

    yearly_stats["popular_percent"] = (
        yearly_stats["popular_games"]
        / yearly_stats["games"] * 100
    )

    yearly_stats["online_percent"] = (
        yearly_stats["games_with_online"]
        / yearly_stats["games"] * 100
    )

    # Медиана Positive только среди игр с отзывами
    review_medians = (
        df[df["has_reviews"]]
        .groupby("release_year")["Positive"]
        .median()
        .rename("median_positive_with_reviews")
    )

    yearly_stats = yearly_stats.join(review_medians)

    # Сортировка
    yearly_stats = yearly_stats.sort_index()

    print("\n" + "=" * 90)
    print("YEARLY GAME MARKET ANALYSIS")
    print("=" * 90)

    print(yearly_stats.round(2).to_string())

    # Сохраняем результаты
    result_path = OUTPUT_PATH / "yearly_statistics.csv"

    yearly_stats.to_csv(
        result_path,
        encoding="utf-8-sig"
    )

    print("\nStatistics saved:", result_path)


if __name__ == "__main__":
    main()
