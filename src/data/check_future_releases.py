
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"

def main():
    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "AppID",
            "Name",
            "Release date",
            "Estimated owners",
            "Price",
            "Positive",
            "Negative",
        ],
        low_memory=False
    )

    df["Release date"] = pd.to_datetime(
        df["Release date"].str.strip(),
        format="%b %d, %Y",
        errors="coerce"
    )

    reference_date = pd.Timestamp("2026-12-20")

    future = df[df["Release date"] > reference_date].copy()

    print("=" * 60)
    print("FUTURE RELEASES")
    print("=" * 60)

    print("Всего игр:", len(df))
    print("Будущих релизов:", len(future))
    print(
        "Доля будущих релизов:",
        round(len(future) / len(df) * 100, 2),
        "%"
    )

    print("\nРаспределение по годам:")
    print(future["Release date"].dt.year.value_counts().sort_index())

    print("\nПримеры будущих релизов:")
    print(
        future.sort_values("Release date")[
            ["AppID", "Name", "Release date", "Estimated owners",
             "Price", "Positive", "Negative"]
        ].head(30).to_string(index=False)
    )


if __name__ == "__main__":
    main()
