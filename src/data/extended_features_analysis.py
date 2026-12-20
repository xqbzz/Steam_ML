
import os
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "data/raw/games/games.csv"
OUTPUT_DIR = "data/outputs"


def parse_list_column(series):
    return (
        series
        .dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("EXTENDED FEATURES ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
    )

    print("\nDataset:", df.shape)

    # =====================================================
    # 1. TAGS
    # =====================================================

    print("\n" + "=" * 70)
    print("TOP TAGS")
    print("=" * 70)

    tags = parse_list_column(df["Tags"])

    tag_counts = tags.value_counts()

    print("\nUnique tags:", len(tag_counts))
    print("\nTop 30 tags:")
    print(tag_counts.head(30).to_string())

    tag_counts.head(50).to_csv(
        f"{OUTPUT_DIR}/top_tags.csv"
    )

    # =====================================================
    # 2. CATEGORIES
    # =====================================================

    print("\n" + "=" * 70)
    print("TOP CATEGORIES")
    print("=" * 70)

    categories = parse_list_column(
        df["Categories"]
    )

    category_counts = categories.value_counts()

    print("\nUnique categories:", len(category_counts))
    print("\nTop 30 categories:")
    print(category_counts.head(30).to_string())

    category_counts.head(50).to_csv(
        f"{OUTPUT_DIR}/top_categories.csv"
    )

    # =====================================================
    # 3. DEVELOPERS
    # =====================================================

    print("\n" + "=" * 70)
    print("DEVELOPERS")
    print("=" * 70)

    developers = parse_list_column(
        df["Developers"]
    )

    developer_counts = developers.value_counts()

    print("Unique developers:", len(developer_counts))
    print("\nTop 20 developers:")
    print(developer_counts.head(20).to_string())

    # =====================================================
    # 4. PUBLISHERS
    # =====================================================

    print("\n" + "=" * 70)
    print("PUBLISHERS")
    print("=" * 70)

    publishers = parse_list_column(
        df["Publishers"]
    )

    publisher_counts = publishers.value_counts()

    print("Unique publishers:", len(publisher_counts))
    print("\nTop 20 publishers:")
    print(publisher_counts.head(20).to_string())

    # =====================================================
    # 5. NUMBER OF TAGS AND CATEGORIES
    # =====================================================

    df["tags_count"] = (
        df["Tags"]
        .fillna("")
        .apply(
            lambda x: len([
                item for item in x.split(",")
                if item.strip()
            ])
        )
    )

    df["categories_count"] = (
        df["Categories"]
        .fillna("")
        .apply(
            lambda x: len([
                item for item in x.split(",")
                if item.strip()
            ])
        )
    )

    print("\n" + "=" * 70)
    print("LIST SIZE STATISTICS")
    print("=" * 70)

    print("\nTags count:")
    print(df["tags_count"].describe())

    print("\nCategories count:")
    print(df["categories_count"].describe())

    # =====================================================
    # 6. DESCRIPTION LENGTH
    # =====================================================

    df["description_length"] = (
        df["About the game"]
        .fillna("")
        .astype(str)
        .str.len()
    )

    print("\n" + "=" * 70)
    print("DESCRIPTION LENGTH")
    print("=" * 70)

    print(df["description_length"].describe())

    # =====================================================
    # 7. SAVE SUMMARY
    # =====================================================

    summary = pd.DataFrame({
        "feature": [
            "Tags",
            "Categories",
            "Developers",
            "Publishers",
            "About the game",
        ],
        "unique_values": [
            df["Tags"].nunique(),
            df["Categories"].nunique(),
            df["Developers"].nunique(),
            df["Publishers"].nunique(),
            df["About the game"].nunique(),
        ],
        "missing_values": [
            df["Tags"].isna().sum(),
            df["Categories"].isna().sum(),
            df["Developers"].isna().sum(),
            df["Publishers"].isna().sum(),
            df["About the game"].isna().sum(),
        ],
    })

    summary.to_csv(
        f"{OUTPUT_DIR}/extended_features_summary.csv",
        index=False,
    )

    print("\nAnalysis completed.")
    print("Results saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
