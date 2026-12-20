
from pathlib import Path

import pandas as pd
import numpy as np

from extended_classification_pipeline import (
    load_data,
    prepare_list_columns,
    split_data,
    TARGET_COLUMN,
    OUTPUT_DIR,
)


def analyze_feature_group(df, column, min_games=100):
    records = []

    total_games = len(df)
    total_popular = df[TARGET_COLUMN].sum()
    overall_rate = total_popular / total_games

    for feature in sorted({
        item
        for values in df[column]
        for item in values
    }):
        mask = df[column].apply(
            lambda values: feature in values
        )

        subset = df.loc[mask]

        games = len(subset)
        popular = int(subset[TARGET_COLUMN].sum())
        popularity_rate = popular / games

        non_popular = games - popular
        popular_without = total_popular - popular
        total_without = total_games - games

        rate_without = (
            popular_without / total_without
            if total_without > 0 else 0
        )

        records.append({
            "feature": feature,
            "games": games,
            "popular_games": popular,
            "popularity_rate": popularity_rate,
            "overall_rate": overall_rate,
            "lift": (
                popularity_rate / overall_rate
                if overall_rate > 0 else 0
            ),
            "rate_without_feature": rate_without,
            "rate_difference": (
                popularity_rate - rate_without
            ),
        })

    result = pd.DataFrame(records)

    result = result[
        result["games"] >= min_games
    ].copy()

    return result.sort_values(
        "rate_difference",
        ascending=False
    ).reset_index(drop=True)


def main():
    print("=" * 70)
    print("TAG AND CATEGORY IMPORTANCE ANALYSIS")
    print("=" * 70)

    df = prepare_list_columns(load_data())

    train_idx, _, _ = split_data(df)
    train = df.loc[train_idx].copy()

    print(f"\nTraining games: {len(train):,}")
    print(
        f"Popular games: "
        f"{train[TARGET_COLUMN].sum():,}"
    )
    print(
        f"Popularity rate: "
        f"{train[TARGET_COLUMN].mean() * 100:.2f}%"
    )

    # Analyze tags.
    tags = analyze_feature_group(
        train,
        "Tags_list",
        min_games=100
    )

    # Analyze categories.
    categories = analyze_feature_group(
        train,
        "Categories_list",
        min_games=100
    )

    columns = [
        "feature",
        "games",
        "popular_games",
        "popularity_rate",
        "lift",
        "rate_without_feature",
        "rate_difference",
    ]

    print("\n" + "=" * 70)
    print("TOP 20 TAGS ASSOCIATED WITH POPULAR GAMES")
    print("=" * 70)

    print(
        tags[columns].head(20).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 70)
    print("TOP 20 TAGS ASSOCIATED WITH LOWER POPULARITY")
    print("=" * 70)

    print(
        tags.sort_values(
            "rate_difference"
        )[columns].head(20).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 70)
    print("TOP 20 CATEGORIES ASSOCIATED WITH POPULAR GAMES")
    print("=" * 70)

    print(
        categories[columns].head(20).to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Save results.
    output_dir = OUTPUT_DIR / "feature_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    tags.to_csv(
        output_dir / "tag_popularity_analysis.csv",
        index=False
    )

    categories.to_csv(
        output_dir / "category_popularity_analysis.csv",
        index=False
    )

    print("\nSaved:")
    print(output_dir / "tag_popularity_analysis.csv")
    print(output_dir / "category_popularity_analysis.csv")


if __name__ == "__main__":
    main()
