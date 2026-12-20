
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "raw" / "games" / "games.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "recommendations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "AppID",
    "Name",
    "Genres",
    "Tags",
    "Categories",
    "About the game",
    "Price",
    "Required age",
]

# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("RECOMMENDATION SYSTEM — DATA ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATA_PATH, low_memory=False)

df = df[FEATURES].copy()

print(f"\nDataset shape: {df.shape}")
print(f"Unique AppID: {df['AppID'].nunique()}")
print(f"Duplicate AppID: {df['AppID'].duplicated().sum()}")

# ============================================================
# MISSING VALUES
# ============================================================

print("\nMISSING VALUES")
print("-" * 65)

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": df.isna().mean() * 100
})

print(missing.round(2))

# ============================================================
# FEATURE COVERAGE
# ============================================================

print("\nFEATURE COVERAGE")
print("-" * 65)

for column in ["Genres", "Tags", "Categories", "About the game"]:
    non_empty = (
        df[column].notna()
        & df[column].astype(str).str.strip().ne("")
    )

    print(
        f"{column:20} "
        f"{non_empty.sum():>8} "
        f"({non_empty.mean() * 100:.2f}%)"
    )

# ============================================================
# DESCRIPTION LENGTH
# ============================================================

df["description_length"] = (
    df["About the game"]
    .fillna("")
    .astype(str)
    .str.len()
)

print("\nDESCRIPTION LENGTH")
print("-" * 65)
print(df["description_length"].describe().round(2))

# ============================================================
# PRICE ANALYSIS
# ============================================================

print("\nPRICE DISTRIBUTION")
print("-" * 65)

print(df["Price"].describe().round(2))

print(
    f"\nFree games: "
    f"{(df['Price'] == 0).sum():,}"
)

# ============================================================
# SAVE
# ============================================================

missing.to_csv(
    OUTPUT_DIR / "missing_values.csv"
)

df.to_csv(
    OUTPUT_DIR / "recommendation_dataset.csv",
    index=False
)

print("\nFiles saved:")
print(OUTPUT_DIR / "missing_values.csv")
print(OUTPUT_DIR / "recommendation_dataset.csv")

print("\nDATA ANALYSIS COMPLETED")
