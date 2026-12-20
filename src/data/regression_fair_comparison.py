
import os

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from classification_pipeline import (
    load_data,
    prepare_features,
    split_data,
)


OUTPUT_DIR = "data/outputs"
RANDOM_STATE = 42


def build_model():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                ["log_price", "platform_count"],
            )
        ],
        remainder="passthrough",
    )

    regressor = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", regressor),
    ])


def evaluate(model, X, y_log, y_original, model_name):
    pred_log = model.predict(X)

    pred_original = np.clip(
        np.expm1(pred_log),
        0,
        None,
    )

    return {
        "model": model_name,
        "samples": len(X),

        "MAE_log": mean_absolute_error(
            y_log, pred_log
        ),

        "RMSE_log": np.sqrt(
            mean_squared_error(y_log, pred_log)
        ),

        "R2_log": r2_score(
            y_log, pred_log
        ),

        "MAE_original": mean_absolute_error(
            y_original, pred_original
        ),

        "RMSE_original": np.sqrt(
            mean_squared_error(y_original, pred_original)
        ),

        "R2_original": r2_score(
            y_original, pred_original
        ),
    }


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("FAIR REGRESSION COMPARISON")
    print("=" * 70)

    # 1. Load data
    df = load_data()
    df, X, y_classification = prepare_features(df)

    y_original = pd.to_numeric(
        df["Positive"],
        errors="coerce",
    )

    valid = y_original.notna()

    X = X.loc[valid]
    y_original = y_original.loc[valid]
    y_classification = y_classification.loc[valid]

    y_log = np.log1p(y_original)

    # 2. Same split for both models
    (
        X_train,
        X_val,
        X_test,
        y_train_class,
        y_val_class,
        y_test_class,
    ) = split_data(X, y_classification)

    y_train = y_log.loc[X_train.index]
    y_test = y_log.loc[X_test.index]

    y_train_original = y_original.loc[X_train.index]
    y_test_original = y_original.loc[X_test.index]

    # 3. Positive-only test subset
    test_positive_mask = y_test_original > 0

    X_test_positive = X_test.loc[test_positive_mask]
    y_test_positive = y_test.loc[test_positive_mask]
    y_test_original_positive = y_test_original.loc[
        test_positive_mask
    ]

    print("\nTEST DATA")
    print("All games:", len(X_test))
    print("Games with Positive > 0:", len(X_test_positive))

    # 4. Model A: train on all games
    print("\n" + "=" * 70)
    print("MODEL A: TRAIN ON ALL GAMES")
    print("=" * 70)

    model_all = build_model()

    model_all.fit(
        X_train,
        y_train,
    )

    print("Training completed.")

    # 5. Model B: train only on positive games
    print("\n" + "=" * 70)
    print("MODEL B: TRAIN ON POSITIVE GAMES")
    print("=" * 70)

    train_positive_mask = y_train_original > 0

    model_positive = build_model()

    model_positive.fit(
        X_train.loc[train_positive_mask],
        y_train.loc[train_positive_mask],
    )

    print("Training completed.")

    # 6. Evaluate both on exactly the same test games
    results = []

    results.append(
        evaluate(
            model_all,
            X_test_positive,
            y_test_positive,
            y_test_original_positive,
            "HGB_All_Games",
        )
    )

    results.append(
        evaluate(
            model_positive,
            X_test_positive,
            y_test_positive,
            y_test_original_positive,
            "HGB_Positive_Only",
        )
    )

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("FAIR MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    results_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regression_fair_comparison.csv",
        ),
        index=False,
    )

    # 7. Compare prediction quality by group
    pred_all = np.clip(
        np.expm1(model_all.predict(X_test_positive)),
        0,
        None,
    )

    pred_positive = np.clip(
        np.expm1(model_positive.predict(X_test_positive)),
        0,
        None,
    )

    group_df = pd.DataFrame({
        "actual": y_test_original_positive,
        "all_games_prediction": pred_all,
        "positive_only_prediction": pred_positive,
    })

    bins = [0, 10, 100, 1000, 10000, np.inf]

    labels = [
        "1-10",
        "11-100",
        "101-1000",
        "1001-10000",
        "10000+",
    ]

    group_df["group"] = pd.cut(
        group_df["actual"],
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    group_results = (
        group_df
        .groupby("group", observed=False)
        .agg(
            games=("actual", "count"),
            actual_median=("actual", "median"),
            all_games_median=("all_games_prediction", "median"),
            positive_only_median=("positive_only_prediction", "median"),
            all_games_MAE=(
                "all_games_prediction",
                lambda x: np.mean(
                    np.abs(
                        x - group_df.loc[x.index, "actual"]
                    )
                ),
            ),
            positive_only_MAE=(
                "positive_only_prediction",
                lambda x: np.mean(
                    np.abs(
                        x - group_df.loc[x.index, "actual"]
                    )
                ),
            ),
        )
        .reset_index()
    )

    print("\n" + "=" * 70)
    print("COMPARISON BY POPULARITY GROUP")
    print("=" * 70)

    print(
        group_results.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    group_results.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regression_fair_comparison_groups.csv",
        ),
        index=False,
    )

    print("\nSaved:")
    print("- regression_fair_comparison.csv")
    print("- regression_fair_comparison_groups.csv")

    print("\nFAIR COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
