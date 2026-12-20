
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.utils.class_weight import compute_sample_weight

from extended_classification_pipeline import (
    load_data,
    prepare_list_columns,
    split_data,
    create_base_features,
    create_extended_features,
    TARGET_COLUMN,
    OUTPUT_DIR,
)


def main():
    print("=" * 70)
    print("EXTENDED FEATURE IMPORTANCE")
    print("=" * 70)

    df = prepare_list_columns(load_data())

    train_idx, val_idx, _ = split_data(df)

    train = df.loc[train_idx].copy()
    val = df.loc[val_idx].copy()

    y_train = train[TARGET_COLUMN]
    y_val = val[TARGET_COLUMN]

    (
        X_train_base,
        X_val_base,
        _,
        _
    ) = create_base_features(
        train, val, val
    )

    (
        X_train,
        X_val,
        _,
        _,
        _
    ) = create_extended_features(
        train,
        val,
        val,
        (
            X_train_base,
            X_val_base,
            X_val_base
        )
    )

    print(f"\nTraining shape: {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")

    model = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=42,
    )

    weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    print("\nTraining model...")
    model.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    print("\nCalculating permutation importance...")
    print("Scoring: average_precision")
    print("Repeats: 3")

    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=3,
        random_state=42,
        n_jobs=-1,
    )

    importance = pd.DataFrame({
        "feature": X_train.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    importance = importance.sort_values(
        "importance_mean",
        ascending=False
    ).reset_index(drop=True)

    def feature_group(name):
        if name.startswith("Tags_list_"):
            return "Tags"
        if name.startswith("Categories_list_"):
            return "Categories"
        if name.startswith("Genres_list_"):
            return "Genres"
        if name.startswith("age_"):
            return "Age"
        if name in [
            "log_price",
            "platform_count",
            "tags_count",
            "categories_count",
            "description_length",
        ]:
            return "Numeric"
        return "Other"

    importance["group"] = (
        importance["feature"].apply(feature_group)
    )

    print("\n" + "=" * 70)
    print("TOP 30 FEATURES")
    print("=" * 70)

    print(
        importance.head(30).to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n" + "=" * 70)
    print("IMPORTANCE BY FEATURE GROUP")
    print("=" * 70)

    group_summary = (
        importance.groupby("group")
        .agg(
            feature_count=("feature", "count"),
            mean_importance=("importance_mean", "mean"),
            total_importance=("importance_mean", "sum"),
            max_importance=("importance_mean", "max"),
        )
        .sort_values("total_importance", ascending=False)
    )

    print(
        group_summary.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    output_dir = OUTPUT_DIR / "feature_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    importance.to_csv(
        output_dir / "permutation_importance.csv",
        index=False
    )

    group_summary.to_csv(
        output_dir / "feature_group_importance.csv"
    )

    print("\nSaved:")
    print(output_dir / "permutation_importance.csv")
    print(output_dir / "feature_group_importance.csv")


if __name__ == "__main__":
    main()
