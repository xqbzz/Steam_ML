
import os

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)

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


# =========================================================
# 1. PREPROCESSOR
# =========================================================

def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                ["log_price", "platform_count"],
            )
        ],
        remainder="passthrough",
    )


# =========================================================
# 2. MODELS
# =========================================================

def build_models():
    return {
        "Ridge": Ridge(
            alpha=1.0,
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }


# =========================================================
# 3. EVALUATION
# =========================================================

def evaluate_model(
    model,
    X,
    y_log,
    y_original,
    dataset_name,
):
    predictions_log = model.predict(X)

    # Метрики логарифмической шкалы
    mae_log = mean_absolute_error(
        y_log,
        predictions_log,
    )

    rmse_log = np.sqrt(
        mean_squared_error(
            y_log,
            predictions_log,
        )
    )

    r2_log = r2_score(
        y_log,
        predictions_log,
    )

    # Возвращаем прогнозы к исходной шкале
    predictions_original = np.expm1(
        predictions_log
    )

    predictions_original = np.clip(
        predictions_original,
        0,
        None,
    )

    metrics = {
        "model": None,
        "dataset": dataset_name,
        "samples": len(X),

        "MAE_log": mae_log,
        "RMSE_log": rmse_log,
        "R2_log": r2_log,

        "MAE_original": mean_absolute_error(
            y_original,
            predictions_original,
        ),

        "RMSE_original": np.sqrt(
            mean_squared_error(
                y_original,
                predictions_original,
            )
        ),

        "R2_original": r2_score(
            y_original,
            predictions_original,
        ),
    }

    return metrics, predictions_log, predictions_original


# =========================================================
# 4. ERROR ANALYSIS BY GROUP
# =========================================================

def analyze_groups(predictions_df):
    bins = [
        0,
        10,
        100,
        1000,
        10000,
        np.inf,
    ]

    labels = [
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
        include_lowest=True,
    )

    predictions_df["absolute_error"] = (
        predictions_df["actual_positive"]
        - predictions_df["predicted_positive"]
    ).abs()

    predictions_df["log_error"] = (
        predictions_df["actual_log"]
        - predictions_df["predicted_log"]
    ).abs()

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
            MAE_log=("log_error", "mean"),
        )
        .reset_index()
    )

    return group_statistics


# =========================================================
# 5. MAIN
# =========================================================

def main():
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    print("=" * 70)
    print("POSITIVE-ONLY REGRESSION")
    print("=" * 70)

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    df = load_data()

    df, X, y_classification = prepare_features(df)

    print("\nDataset loaded.")
    print("Games:", len(df))
    print("Features:", X.shape[1])

    # -----------------------------------------------------
    # TARGET
    # -----------------------------------------------------

    y_original = pd.to_numeric(
        df["Positive"],
        errors="coerce",
    )

    valid_mask = y_original.notna()

    X = X.loc[valid_mask]
    y_original = y_original.loc[valid_mask]
    y_classification = y_classification.loc[valid_mask]

    y_log = np.log1p(y_original)

    # -----------------------------------------------------
    # DATA SPLIT
    # -----------------------------------------------------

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

    # Получаем target по индексам выборок
    y_train_original = y_original.loc[X_train.index]
    y_val_original = y_original.loc[X_val.index]
    y_test_original = y_original.loc[X_test.index]

    y_train_log = y_log.loc[X_train.index]
    y_val_log = y_log.loc[X_val.index]
    y_test_log = y_log.loc[X_test.index]

    print("\nORIGINAL DATA SPLIT")
    print("Train:", len(X_train))
    print("Validation:", len(X_val))
    print("Test:", len(X_test))

    # -----------------------------------------------------
    # FILTER POSITIVE REVIEWS
    # -----------------------------------------------------

    train_mask = y_train_original > 0
    val_mask = y_val_original > 0
    test_mask = y_test_original > 0

    X_train_positive = X_train.loc[train_mask]
    X_val_positive = X_val.loc[val_mask]
    X_test_positive = X_test.loc[test_mask]

    y_train_positive = y_train_log.loc[train_mask]
    y_val_positive = y_val_log.loc[val_mask]
    y_test_positive = y_test_log.loc[test_mask]

    y_val_original_positive = y_val_original.loc[val_mask]
    y_test_original_positive = y_test_original.loc[test_mask]

    print("\nPOSITIVE-ONLY DATA SPLIT")
    print("Train:", len(X_train_positive))
    print("Validation:", len(X_val_positive))
    print("Test:", len(X_test_positive))

    print("\nZero values excluded from regression training.")

    # -----------------------------------------------------
    # TRAIN AND EVALUATE MODELS
    # -----------------------------------------------------

    models = build_models()

    results = []
    predictions_by_model = {}

    for model_name, estimator in models.items():

        print("\n" + "=" * 70)
        print("TRAINING:", model_name)
        print("=" * 70)

        model = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", estimator),
            ]
        )

        model.fit(
            X_train_positive,
            y_train_positive,
        )

        print("Training completed.")

        # VALIDATION
        val_metrics, _, _ = evaluate_model(
            model,
            X_val_positive,
            y_val_positive,
            y_val_original_positive,
            "Validation",
        )

        val_metrics["model"] = model_name
        results.append(val_metrics)

        print("\nVALIDATION")

        for key, value in val_metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                print(f"{key}: {value:.4f}")

        # TEST
        test_metrics, test_predictions_log, test_predictions_original = (
            evaluate_model(
                model,
                X_test_positive,
                y_test_positive,
                y_test_original_positive,
                "Test",
            )
        )

        test_metrics["model"] = model_name
        results.append(test_metrics)

        print("\nTEST")

        for key, value in test_metrics.items():
            if isinstance(value, (int, float, np.integer, np.floating)):
                print(f"{key}: {value:.4f}")

        predictions_by_model[model_name] = {
            "log": test_predictions_log,
            "original": test_predictions_original,
        }

    # -----------------------------------------------------
    # SAVE MODEL COMPARISON
    # -----------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "model",
            "dataset",
            "samples",
            "MAE_log",
            "RMSE_log",
            "R2_log",
            "MAE_original",
            "RMSE_original",
            "R2_original",
        ]
    ]

    results_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regression_positive_only_comparison.csv",
        ),
        index=False,
    )

    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # -----------------------------------------------------
    # SELECT MODEL USING VALIDATION RMSE
    # -----------------------------------------------------

    validation_results = results_df[
        results_df["dataset"] == "Validation"
    ]

    best_model_name = (
        validation_results
        .sort_values("RMSE_log")
        .iloc[0]["model"]
    )

    print("\nSelected model:", best_model_name)

    # -----------------------------------------------------
    # ERROR ANALYSIS FOR SELECTED MODEL
    # -----------------------------------------------------

    selected_predictions = predictions_by_model[
        best_model_name
    ]

    predictions_df = pd.DataFrame(
        {
            "actual_positive": y_test_original_positive,
            "predicted_positive": selected_predictions["original"],
            "actual_log": y_test_positive,
            "predicted_log": selected_predictions["log"],
        },
        index=X_test_positive.index,
    )

    predictions_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regression_positive_only_predictions.csv",
        ),
        index=True,
    )

    group_statistics = analyze_groups(
        predictions_df.copy()
    )

    group_statistics.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "regression_positive_only_error_groups.csv",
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

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("POSITIVE-ONLY REGRESSION COMPLETED")
    print("=" * 70)

    print("Selected model:", best_model_name)

    print("\nSaved files:")
    print("- regression_positive_only_comparison.csv")
    print("- regression_positive_only_predictions.csv")
    print("- regression_positive_only_error_groups.csv")


if __name__ == "__main__":
    main()
