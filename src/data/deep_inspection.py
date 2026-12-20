
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"

def main():
    columns = [
        "Name",
        "Release date",
        "Estimated owners",
        "Peak CCU",
        "Price",
        "Metacritic score",
        "User score",
        "Positive",
        "Negative",
        "Average playtime forever",
        "Genres",
        "Categories",
        "Tags",
        "About the game",
        "Reviews",
        "Uses AI",
    ]

    print("Загрузка выбранных столбцов...")
    df = pd.read_csv(
        DATA_PATH,
        usecols=columns,
        low_memory=False
    )

    # 1. Формат Estimated owners
    print("\n" + "=" * 60)
    print("ESTIMATED OWNERS")
    print("=" * 60)
    print(df["Estimated owners"].value_counts().head(20))

    # 2. Формат дат
    print("\n" + "=" * 60)
    print("RELEASE DATE EXAMPLES")
    print("=" * 60)
    print(df["Release date"].drop_duplicates().head(20).to_string(index=False))

    # 3. Значения Uses AI
    print("\n" + "=" * 60)
    print("USES AI")
    print("=" * 60)
    print(df["Uses AI"].value_counts(dropna=False).to_string())

    # 4. Доля нулей в числовых признаках
    print("\n" + "=" * 60)
    print("ZERO VALUES")
    print("=" * 60)

    numeric_columns = df.select_dtypes(include="number").columns

    zero_stats = pd.DataFrame({
        "zero_count": (df[numeric_columns] == 0).sum(),
        "zero_percent": (
            (df[numeric_columns] == 0).mean() * 100
        ).round(2)
    })

    print(zero_stats.sort_values(
        "zero_percent",
        ascending=False
    ).to_string())

    # 5. Примеры текстовых признаков
    print("\n" + "=" * 60)
    print("TEXT COLUMN EXAMPLES")
    print("=" * 60)

    for column in [
        "Genres",
        "Categories",
        "Tags",
        "About the game",
        "Reviews",
    ]:
        print(f"\n--- {column} ---")
        examples = df[column].dropna().head(3)

        for value in examples:
            print(str(value)[:500])
            print("-" * 40)


if __name__ == "__main__":
    main()
