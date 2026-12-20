
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from classification_pipeline import (
    load_data,
    prepare_features,
)


OUTPUT_DIR = "data/outputs"


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # =====================================================
    # 1. LOAD DATA
    # =====================================================

    print("=" * 70)
    print("REGRESSION TARGET ANALYSIS")
    print("=" * 70)

    df = load_data()

    # Используем ту же фильтрацию и набор признаков,
    # что и в задаче классификации.
    df, X, y_classification = prepare_features(df)

    print("\nDataset loaded.")
    print("Games:", len(df))
    print("Features:", X.shape[1])

    # =====================================================
    # 2. TARGET VARIABLE
    # =====================================================

    target = pd.to_numeric(
        df["Positive"],
        errors="coerce"
    )

    target = target.clip(lower=0)

    log_target = np.log1p(target)

    print("\n" + "=" * 70)
    print("TARGET STATISTICS")
    print("=" * 70)

    print("\nPositive reviews:")
    print(target.describe(percentiles=[
        0.25, 0.50, 0.75, 0.90, 0.95, 0.99
    ]))

    print("\nLog1p(Positive):")
    print(log_target.describe(percentiles=[
        0.25, 0.50, 0.75, 0.90, 0.95, 0.99
    ]))

    # =====================================================
    # 3. ZERO VALUES
    # =====================================================

    zero_count = (target == 0).sum()
    nonzero_count = (target > 0).sum()

    print("\n" + "=" * 70)
    print("ZERO VALUES")
    print("=" * 70)

    print("Games without positive reviews:", zero_count)
    print("Games with positive reviews:", nonzero_count)
    print(
        "Zero share:",
        round(zero_count / len(target) * 100, 2),
        "%"
    )

    # =====================================================
    # 4. SAVE TARGET STATISTICS
    # =====================================================

    statistics = pd.DataFrame({
        "metric": [
            "games",
            "mean",
            "median",
            "std",
            "min",
            "25%",
            "50%",
            "75%",
            "90%",
            "95%",
            "99%",
            "max",
            "zero_count",
            "zero_share_percent",
        ],
        "value": [
            len(target),
            target.mean(),
            target.median(),
            target.std(),
            target.min(),
            target.quantile(0.25),
            target.quantile(0.50),
            target.quantile(0.75),
            target.quantile(0.90),
            target.quantile(0.95),
            target.quantile(0.99),
            target.max(),
            zero_count,
            zero_count / len(target) * 100,
        ]
    })

    statistics.to_csv(
        os.path.join(OUTPUT_DIR, "regression_target_statistics.csv"),
        index=False
    )

    # =====================================================
    # 5. ORIGINAL DISTRIBUTION
    # =====================================================

    plt.figure(figsize=(10, 6))

    plt.hist(
        target,
        bins=100,
        color="steelblue",
        edgecolor="black",
        alpha=0.8
    )

    plt.title("Distribution of Positive Reviews")
    plt.xlabel("Positive reviews")
    plt.ylabel("Number of games")
    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "regression_target_distribution.png"),
        dpi=300
    )

    plt.close()

    # =====================================================
    # 6. LOG TRANSFORMED DISTRIBUTION
    # =====================================================

    plt.figure(figsize=(10, 6))

    plt.hist(
        log_target,
        bins=100,
        color="darkorange",
        edgecolor="black",
        alpha=0.8
    )

    plt.title("Distribution of log1p(Positive)")
    plt.xlabel("log1p(Positive)")
    plt.ylabel("Number of games")
    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "regression_log_target_distribution.png"),
        dpi=300
    )

    plt.close()

    # =====================================================
    # 7. BOXPLOT
    # =====================================================

    plt.figure(figsize=(10, 5))

    plt.boxplot(
        log_target,
        vert=False,
        showfliers=False
    )

    plt.title("Boxplot of log1p(Positive)")
    plt.xlabel("log1p(Positive)")
    plt.grid(axis="x", alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "regression_target_boxplot.png"),
        dpi=300
    )

    plt.close()

    # =====================================================
    # 8. SUMMARY
    # =====================================================

    print("\n" + "=" * 70)
    print("REGRESSION TARGET ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nSaved files:")
    print("- regression_target_statistics.csv")
    print("- regression_target_distribution.png")
    print("- regression_log_target_distribution.png")
    print("- regression_target_boxplot.png")

    print("\nTarget variable: Positive")
    print("Transformed target: log1p(Positive)")


if __name__ == "__main__":
    main()
