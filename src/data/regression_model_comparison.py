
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


def build_preprocessor():
    numeric_features = [
        "log_price",
        "platform_count",
    ]

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features,
            )
        ],
        remainder="passthrough",
    )


def build_models():
    models = {
        "Ridge": Ridge(
            alpha=1.0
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

    return models



def evaluate_model(
    model,
    X,
    y_log,
    y_original,
    dataset_name,
):
    # Исходные прогнозы на логарифмической шкале
    predictions_log = model.predict(X)

    # Метрики логарифмической шкалы:
    # не обрезаем отрицательные прогнозы.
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

    # Возвращаем прогнозы к исходной шкале.
    predictions_original = np.expm1(
        predictions_log
    )

    # Количество отзывов не может быть отрицательным.
    predictions_original = np.clip(
        predictions_original,
        0,
        None,
    )

    metrics = {
        "dataset": dataset_name,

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

    return metrics



def main():
    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    print("=" * 70)
    print("REGRESSION MODEL COMPARISON")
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

    # Убираем возможные пропуски в целевой переменной.
    valid_mask = y_log.notna()

    X = X.loc[valid_mask]
    y_original = y_original.loc[valid_mask]
    y_log = y_log.loc[valid_mask]
    y_classification = y_classification.loc[valid_mask]

    # =====================================================
    # 3. DATA SPLIT
    # =====================================================

    # Используем функцию общего pipeline.
    # Разбиение стратифицируется по бинарному target,
    # чтобы сохранить баланс популярных игр.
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

    # Берём регрессионный target по индексам
    # соответствующих выборок.
    y_train = y_log.loc[X_train.index]
    y_val = y_log.loc[X_val.index]
    y_test = y_log.loc[X_test.index]

    y_train_original = y_original.loc[X_train.index]
    y_val_original = y_original.loc[X_val.index]
    y_test_original = y_original.loc[X_test.index]

    print("\nDATA SPLIT")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    print("\nTarget: log1p(Positive)")

    # =====================================================
    # 4. BUILD MODELS
    # =====================================================

    models = build_models()

    results = []

    # =====================================================
    # 5. TRAINING AND VALIDATION
    # =====================================================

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
            X_train,
            y_train,
        )

        print("Training completed.")

        # Validation
        val_metrics = evaluate_model(
            model,
            X_val,
            y_val,
            y_val_original,
            "Validation",
        )

        val_metrics["model"] = model_name

        results.append(val_metrics)

        print("\nVALIDATION RESULTS")

        for metric, value in val_metrics.items():
            if metric not in ["dataset", "model"]:
                print(f"{metric}: {value:.4f}")

        # Test
        test_metrics = evaluate_model(
            model,
            X_test,
            y_test,
            y_test_original,
            "Test",
        )

        test_metrics["model"] = model_name

        results.append(test_metrics)

        print("\nTEST RESULTS")

        for metric, value in test_metrics.items():
            if metric not in ["dataset", "model"]:
                print(f"{metric}: {value:.4f}")

    # =====================================================
    # 6. SAVE RESULTS
    # =====================================================

    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "model",
            "dataset",
            "MAE_log",
            "RMSE_log",
            "R2_log",
            "MAE_original",
            "RMSE_original",
            "R2_original",
        ]
    ]

    results_path = os.path.join(
        OUTPUT_DIR,
        "regression_model_comparison.csv",
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    print("\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nResults saved:", results_path)

    print("\nREGRESSION MODEL COMPARISON COMPLETED")


if __name__ == "__main__":
    main()
