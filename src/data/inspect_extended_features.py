
import pandas as pd

DATA_PATH = "data/raw/games/games.csv"


def main():
    print("=" * 70)
    print("RAW DATASET EXTENDED FEATURES INSPECTION")
    print("=" * 70)

    # Загружаем исходный CSV, минуя classification_pipeline
    df = pd.read_csv(DATA_PATH)

    print("\nDataset shape:", df.shape)

    print("\nALL COLUMNS:")
    for i, column in enumerate(df.columns, start=1):
        print(f"{i}. {column}")

    target_columns = [
        "Tags",
        "Categories",
        "Developers",
        "Publishers",
        "About the game",
    ]

    for column in target_columns:
        print("\n" + "-" * 70)
        print(f"COLUMN: {column}")
        print("-" * 70)

        if column not in df.columns:
            print("Column not found in raw CSV!")
            continue

        print("Data type:", df[column].dtype)
        print("Missing:", df[column].isna().sum())

        print(
            "Missing share:",
            round(df[column].isna().mean() * 100, 2),
            "%",
        )

        print("Unique values:", df[column].nunique())

        print("\nExamples:")

        examples = df[column].dropna().head(5)

        for value in examples:
            print(str(value)[:500])
            print()

    print("\n" + "=" * 70)
    print("INSPECTION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
