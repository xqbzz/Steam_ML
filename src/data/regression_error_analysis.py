
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

    model = HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("REGRESSION ERROR ANALYSIS")
    print("=" * 70)

    # =====================================================
    # 1. LOAD DATA
    # =====================================================

    df = load_data()
    df, X, y_classification = prepare_features(df)

    print("\nDataset loaded.")
    print("Games:", len(df))
    print("Features:", X.shape[1])

    # =====================================================
    # 2. PREPARE TARGET
    # =====================================================

    y_original = pd.to_numeric(
        df["Positive"],
        errors="coerce",
    ).clip(lower=0)

    y_log = np.log1p(y_original)

    valid_mask = y_log.notna()

    X = X.loc[valid_mask]
    y_original = y_original.loc[valid_mask]
    y_log = y_log.loc[valid_mask]
    y_classification = y_classification.loc[valid_mask]

    # =====================================================
    # 3. DATA SPLIT
    # =====================================================

    (
        X_train,
        X_val,
        X_test,
        y_train_class,
        y_val_class,
        y_test_class,
    ) = split_data(
        X,
        y_classification,
    )

    y_train = y_log.loc[X_train.index]
    y_test = y_log.loc[X_test.index]

    y_test_original = y_original.loc[X_test.index]

    print("\nTest samples:", len(X_test))

    # =====================================================
    # 4. TRAIN MODEL
    # =====================================================

    print("\nTraining HistGradientBoosting...")

    model = build_model()

    model.fit(
        X_train,
        y_train,
    )

    print("Training completed.")

    # =====================================================
    # 5. PREDICTIONS
    # =====================================================

    predictions_log = model.predict(X_test)

    predictions_original = np.expm1(
        predictions_log
    )

    predictions_original = np.clip(
        predictions_original,
        0,
        None,
    )

    # =====================================================
    # 6. METRICS
    # =====================================================

    mae_log = mean_absolute_error(
        y_test,
        predictions_log,
    )

    rmse_log = np.sqrt(
        mean_squared_error(
            y_test,
            predictions_log,
        )
    )

    r2_log = r2_score(
        y_test,
        predictions_log,
    )

    mae_original = mean_absolute_error(
        y_test_original,
        predictions_original,
    )

    rmse_original = np.sqrt(
        mean_squared_error(
            y_test_original,
            predictions_original,
        )
    )

    r2_original = r2_score(
        y_test_original,
        predictions_original,
    )

    print("\n" + "=" * 70)
    print("TEST METRICS")
    print("=" * 70)

    print("MAE log:", round(mae_log, 4))
    print("RMSE log:", round(rmse_log, 4))
    print("R2 log:", round(r2_log, 4))

    print("MAE original:", round(mae_original, 4))
    print("RMSE original:", round(rmse_original, 4))
    print("R2 original:", round(r2_original, 4))

    # =====================================================
    # 7. PREDICTION DATAFRAME
    # =====================================================

    predictions_df = pd.DataFrame(
        {
            "actual_positive": y_test_original,
            "predicted_positive": predictions_original,
            "actual_log": y_test,
            "predicted_log": predictions_log,
        },
        index=X_test.index,
    )

    predictions_df["absolute_error"] = (
        predictions_df["actual_positive"]
        - predictions_df["predicted_positive"]
    ).abs()

    predictions_df["log_error"] = (
        predictions_df["actual_log"]
        - predictions_df["predicted_log"]
    )

    predictions_df["relative_error_percent"] = (
        predictions_df["absolute_error"]
        / predictions_df["actual_positive"].replace(0, np.nan)
        * 100
    )

    predictions_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regression_predictions.csv",
        ),
        index=True,
    )

    # =====================================================
    # 8. ERROR ANALYSIS BY TARGET GROUP
    # =====================================================

    bins = [
        -1,
        0,
        10,
        100,
        1000,
        10000,
        np.inf,
    ]

    labels = [
        "0",
        "1-10",
        "11-100",
        "101-1000",
        "1001-10000",
        "10000+",
    ]

    predictions_df["actual_group"] = pd.cut(
        predictions_df["actual_positive"],
        bins=bins,
        labels=labels,
    )

    group_statistics = (
        predictions_df
        .groupby(
            "actual_group",
            observed=False,
        )
        .agg(
            games=("actual_positive", "count"),
            actual_median=("actual_positive", "median"),
            predicted_median=("predicted_positive", "median"),
            actual_mean=("actual_positive", "mean"),
            predicted_mean=("predicted_positive", "mean"),
            MAE=("absolute_error", "mean"),
            MAE_log=("log_error", lambda x: np.mean(np.abs(x))),
        )
        .reset_index()
    )

    group_statistics.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regression_error_by_group.csv",
        ),
        index=False,
    )

    print("\n" + "=" * 70)
    print("ERROR ANALYSIS BY POPULARITY GROUP")
    print("=" * 70)

    print(
        group_statistics.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    # =====================================================
    # 9. OVERALL PREDICTION BIAS
    # =====================================================

    mean_error = (
        predictions_df["predicted_positive"]
        - predictions_df["actual_positive"]
    ).mean()

    median_error = (
        predictions_df["predicted_positive"]
        - predictions_df["actual_positive"]
    ).median()

    print("\n" + "=" * 70)
    print("PREDICTION BIAS")
    print("=" * 70)

    print("Mean prediction error:", round(mean_error, 2))
    print("Median prediction error:", round(median_error, 2))

    # Положительное значение означает переоценку,
    # отрицательное — недооценку.

    # =====================================================
    # 10. ACTUAL VS PREDICTED
    # =====================================================

    sample = predictions_df.sample(
        n=min(5000, len(predictions_df)),
        random_state=RANDOM_STATE,
    )

    plt.figure(figsize=(9, 7))

    plt.scatter(
        sample["actual_log"],
        sample["predicted_log"],
        alpha=0.25,
        s=12,
    )

    max_value = max(
        sample["actual_log"].max(),
        sample["predicted_log"].max(),
    )

    plt.plot(
        [0, max_value],
        [0, max_value],
        linestyle="--",
        color="red",
    )

    plt.xlabel("Actual log1p(Positive)")
    plt.ylabel("Predicted log1p(Positive)")
    plt.title("Actual vs Predicted")
    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "regression_actual_vs_predicted.png",
        ),
        dpi=300,
    )

    plt.close()

    # =====================================================
    # 11. RESIDUAL DISTRIBUTION
    # =====================================================

    residuals = (
        predictions_df["actual_log"]
        - predictions_df["predicted_log"]
    )

    plt.figure(figsize=(9, 6))

    plt.hist(
        residuals,
        bins=80,
        edgecolor="black",
        alpha=0.8,
    )

    plt.axvline(
        0,
        color="red",
        linestyle="--",
    )

    plt.xlabel("Residual (actual - predicted)")
    plt.ylabel("Number of games")
    plt.title("Regression Residual Distribution")
    plt.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "regression_residual_distribution.png",
        ),
        dpi=300,
    )

    plt.close()

    # =====================================================
    # 12. TOP PREDICTION ERRORS
    # =====================================================

    top_errors = predictions_df.sort_values(
        "absolute_error",
        ascending=False,
    ).head(100)

    top_errors.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regression_top_errors.csv",
        ),
        index=True,
    )

    print("\nTop 100 largest errors saved.")

    # =====================================================
    # 13. SUMMARY
    # =====================================================

    print("\n" + "=" * 70)
    print("REGRESSION ERROR ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nSaved files:")
    print("- regression_predictions.csv")
    print("- regression_error_by_group.csv")
    print("- regression_actual_vs_predicted.png")
    print("- regression_residual_distribution.png")
    print("- regression_top_errors.csv")


if __name__ == "__main__":
    main()
