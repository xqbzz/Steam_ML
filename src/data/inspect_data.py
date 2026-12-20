
from pathlib import Path

import pandas as pd


# ==========================================
# 1. PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data(path: Path) -> pd.DataFrame:
    """Загружает исходный CSV-файл."""

    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    print("Загрузка датасета...")

    df = pd.read_csv(path, low_memory=False)

    print("Данные успешно загружены!")

    return df


# ==========================================
# 3. GENERAL INFORMATION
# ==========================================

def show_general_info(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("GENERAL INFORMATION")
    print("=" * 60)

    print(f"Количество строк: {df.shape[0]:,}")
    print(f"Количество столбцов: {df.shape[1]}")

    print("\nНазвания столбцов:")

    for column in df.columns:
        print(f"- {column}")


# ==========================================
# 4. DATA TYPES
# ==========================================

def show_data_types(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("DATA TYPES")
    print("=" * 60)

    print(df.dtypes.to_string())


# ==========================================
# 5. MISSING VALUES
# ==========================================

def show_missing_values(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("MISSING VALUES")
    print("=" * 60)

    missing = df.isna().sum()

    result = pd.DataFrame({
        "missing_count": missing,
        "missing_percent": (missing / len(df) * 100).round(2)
    })

    result = result.sort_values(
        by="missing_percent",
        ascending=False
    )

    print(result.to_string())


# ==========================================
# 6. DUPLICATES
# ==========================================

def show_duplicates(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("DUPLICATES")
    print("=" * 60)

    print(f"Полностью дублирующихся строк: {df.duplicated().sum():,}")

    if "AppID" in df.columns:
        print(
            "Повторяющихся AppID:",
            df["AppID"].duplicated().sum()
        )


# ==========================================
# 7. NUMERICAL STATISTICS
# ==========================================

def show_statistics(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("NUMERICAL STATISTICS")
    print("=" * 60)

    print(df.describe(include="number").T.to_string())


# ==========================================
# 8. RANDOM SAMPLES
# ==========================================

def show_samples(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("RANDOM GAMES")
    print("=" * 60)

    print(
        df.sample(
            n=min(5, len(df)),
            random_state=42
        ).to_string(index=False)
    )


# ==========================================
# 9. MAIN
# ==========================================

def main() -> None:

    df = load_data(DATA_PATH)

    show_general_info(df)
    show_data_types(df)
    show_missing_values(df)
    show_duplicates(df)
    show_statistics(df)
    show_samples(df)


if __name__ == "__main__":
    main()
