
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"


def main():
    columns = [
        "AppID",
        "Release date",
        "Estimated owners",
        "Peak CCU",
        "Positive",
        "Negative",
    ]

    df = pd.read_csv(
        DATA_PATH,
        usecols=columns,
        low_memory=False
    )

    # 1. Проверяем формат диапазонов владельцев
    print("\n" + "=" * 60)
    print("OWNERS FORMAT VALIDATION")
    print("=" * 60)

    owners = df["Estimated owners"].astype("string").str.strip()

    valid_format = owners.str.fullmatch(
        r"\d+\s*-\s*\d+",
        na=False
    )

    print("Всего записей:", len(df))
    print("Корректный формат:", valid_format.sum())
    print("Некорректный формат:", (~valid_format).sum())

    print("\nНекорректные значения:")
    print(owners[~valid_format].value_counts().head(20))

    # 2. Сравниваем группы владельцев
    print("\n" + "=" * 60)
    print("ZERO OWNERS COMPARISON")
    print("=" * 60)

    df["owners_zero"] = owners.eq("0 - 0")

    comparison = df.groupby("owners_zero").agg(
        games=("AppID", "count"),
        mean_positive=("Positive", "mean"),
        median_positive=("Positive", "median"),
        mean_negative=("Negative", "mean"),
        median_negative=("Negative", "median"),
        mean_peak_ccu=("Peak CCU", "mean"),
        median_peak_ccu=("Peak CCU", "median"),
    )

    print(comparison.round(2).to_string())

    # 3. Проверяем даты
    print("\n" + "=" * 60)
    print("DATE VALIDATION")
    print("=" * 60)

    dates = df["Release date"].astype("string").str.strip()

    parsed_dates = pd.to_datetime(
        dates,
        format="%b %d, %Y",
        errors="coerce"
    )

    print("Успешно распознано:", parsed_dates.notna().sum())
    print("Не распознано:", parsed_dates.isna().sum())

    print("\nПримеры нераспознанных дат:")
    print(dates[parsed_dates.isna()].value_counts().head(20))

    if parsed_dates.notna().any():
        print("\nМинимальная дата:", parsed_dates.min())
        print("Максимальная дата:", parsed_dates.max())


if __name__ == "__main__":
    main()
