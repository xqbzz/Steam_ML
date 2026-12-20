
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Пути проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "outputs"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Настройки графиков
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def load_data():
    print("Загрузка данных...")

    df = pd.read_csv(DATA_PATH, low_memory=False)

    df["Release date"] = pd.to_datetime(
        df["Release date"].str.strip(),
        format="%b %d, %Y",
        errors="coerce"
    )

    df["release_year"] = df["Release date"].dt.year

    # Числовая оценка владельцев — середина интервала
    owners = df["Estimated owners"].str.extract(
        r"(\d+)\s*-\s*(\d+)"
    )

    lower = pd.to_numeric(owners[0], errors="coerce")
    upper = pd.to_numeric(owners[1], errors="coerce")

    df["estimated_owners_mid"] = (lower + upper) / 2

    df["owners_unknown"] = (
        df["Estimated owners"] == "0 - 0"
    ).astype(int)

    df.loc[
        df["owners_unknown"] == 1,
        "estimated_owners_mid"
    ] = float("nan")

    print(f"Загружено игр: {len(df):,}")

    return df


def plot_release_years(df):
    data = df[
        df["release_year"].notna()
        & (df["release_year"] <= 2026)
    ]

    counts = data["release_year"].value_counts().sort_index()

    plt.figure()
    counts.plot(kind="bar")

    plt.title("Number of Steam Games Released by Year")
    plt.xlabel("Release Year")
    plt.ylabel("Number of Games")
    plt.tight_layout()

    plt.savefig(OUTPUT_PATH / "release_years.png", dpi=150)
    plt.show()


def plot_popularity_distribution(df):
    data = df[df["Positive"] > 0].copy()

    plt.figure()
    sns.histplot(
        data=data,
        x="Positive",
        bins=100
    )

    plt.xscale("log")
    plt.title("Distribution of Positive Reviews")
    plt.xlabel("Positive Reviews (log scale)")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "positive_reviews.png",
        dpi=150
    )
    plt.show()


def plot_top_genres(df):
    genres = (
        df["Genres"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )

    top_genres = genres.value_counts().head(15)

    plt.figure()
    sns.barplot(
        x=top_genres.values,
        y=top_genres.index
    )

    plt.title("Top 15 Steam Game Genres")
    plt.xlabel("Number of Games")
    plt.ylabel("Genre")
    plt.tight_layout()

    plt.savefig(OUTPUT_PATH / "top_genres.png", dpi=150)
    plt.show()


def plot_price_distribution(df):
    data = df[df["Price"] > 0]

    plt.figure()
    sns.histplot(
        data=data,
        x="Price",
        bins=80
    )

    plt.xlim(0, data["Price"].quantile(0.99))

    plt.title("Steam Game Price Distribution")
    plt.xlabel("Price")
    plt.ylabel("Number of Games")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "price_distribution.png",
        dpi=150
    )
    plt.show()


def plot_ai_distribution(df):
    data = df["Uses AI"].value_counts(dropna=False)

    plt.figure()
    data.plot(kind="bar")

    plt.title("Games Using AI")
    plt.xlabel("Uses AI")
    plt.ylabel("Number of Games")
    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "ai_distribution.png",
        dpi=150
    )
    plt.show()


def main():
    df = load_data()
    print_eda_statistics(df)

    print("\nСоздание графиков...")

    plot_release_years(df)
    plot_popularity_distribution(df)
    plot_top_genres(df)
    plot_price_distribution(df)
    plot_ai_distribution(df)

    print("\nEDA-графики сохранены в data/outputs/")


def print_eda_statistics(df):
    print("\n" + "=" * 60)
    print("EDA STATISTICS")
    print("=" * 60)

    print("\n1. RELEASE YEARS")
    print(df["release_year"].value_counts().sort_index().tail(15))

    print("\n2. POSITIVE REVIEWS")
    print(df["Positive"].describe(percentiles=[
        0.25, 0.50, 0.75, 0.90, 0.95, 0.99
    ]).round(2))

    print("\n3. TOP 15 GENRES")
    genres = (
        df["Genres"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )
    print(genres.value_counts().head(15))

    print("\n4. PRICE")
    print(df["Price"].describe(percentiles=[
        0.25, 0.50, 0.75, 0.90, 0.95, 0.99
    ]).round(2))

    print("\n5. AI GAMES")
    print(df["Uses AI"].value_counts(dropna=False))

    print("\n6. POPULARITY BY AI")
    print(
        df.groupby("Uses AI").agg(
            games=("AppID", "count"),
            median_positive=("Positive", "median"),
            mean_positive=("Positive", "mean"),
            median_peak_ccu=("Peak CCU", "median"),
        ).round(2)
    )


if __name__ == "__main__":
    main()
