
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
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


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

RESULTS_DIR = OUTPUT_DIR / "model_comparison"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MODELS
# ============================================================

def build_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),

        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.08,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            random_state=RANDOM_STATE,
        ),
    }


# ============================================================
# THRESHOLD SELECTION
# ============================================================

def find_best_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    # The last precision/recall point has no corresponding threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    f1_values = (
        2 * precision * recall
        / (precision + recall + 1e-12)
    )

    best_index = np.argmax(f1_values)

    return (
        float(thresholds[best_index]),
        float(f1_values[best_index])
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    model_name,
    feature_set,
):
    print("\n" + "=" * 70)
    print(f"{feature_set} | {model_name}")
    print("=" * 70)

    # Balanced weights for HistGradientBoosting.
    fit_kwargs = {}

    if model_name == "HistGradientBoosting":
        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train
        )

        fit_kwargs["sample_weight"] = sample_weights

    print("Training...")
    model.fit(X_train, y_train, **fit_kwargs)

    # Threshold selection on validation only.
    val_probabilities = model.predict_proba(X_val)[:, 1]

    threshold, val_best_f1 = find_best_threshold(
        y_val,
        val_probabilities
    )

    print(f"Validation best threshold: {threshold:.5f}")
    print(f"Validation best F1: {val_best_f1:.4f}")

    # Final evaluation on untouched test set.
    test_probabilities = model.predict_proba(X_test)[:, 1]
    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    metrics = {
        "feature_set": feature_set,
        "model": model_name,
        "threshold": threshold,
        "validation_f1": val_best_f1,
        "ROC_AUC": roc_auc_score(
            y_test,
            test_probabilities
        ),
        "PR_AUC": average_precision_score(
            y_test,
            test_probabilities
        ),
        "Accuracy": accuracy_score(
            y_test,
            test_predictions
        ),
        "Precision": precision_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "Predicted_positive": int(
            test_predictions.sum()
        ),
    }

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    ).ravel()

    metrics.update({
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    })

    print("\nTEST RESULTS")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    return metrics


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    warnings.filterwarnings(
        "ignore",
        message="unknown class"
    )

    print("=" * 70)
    print("BASELINE VS EXTENDED CLASSIFICATION")
    print("=" * 70)

    # Load and prepare the same data and deterministic split.
    df = load_data()
    df = prepare_list_columns(df)

    train_idx, val_idx, test_idx = split_data(df)

    train_df = df.loc[train_idx].copy()
    val_df = df.loc[val_idx].copy()
    test_df = df.loc[test_idx].copy()

    y_train = train_df[TARGET_COLUMN]
    y_val = val_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    # Build baseline features.
    (
        X_train_base,
        X_val_base,
        X_test_base,
        _
    ) = create_base_features(
        train_df,
        val_df,
        test_df
    )

    # Build extended features.
    (
        X_train_ext,
        X_val_ext,
        X_test_ext,
        _,
        _
    ) = create_extended_features(
        train_df,
        val_df,
        test_df,
        (
            X_train_base,
            X_val_base,
            X_test_base
        )
    )

    feature_sets = {
        "Baseline": (
            X_train_base,
            X_val_base,
            X_test_base,
        ),
        "Extended": (
            X_train_ext,
            X_val_ext,
            X_test_ext,
        ),
    }

    all_results = []

    # Run all models on both feature sets.
    for feature_set, (X_train, X_val, X_test) in feature_sets.items():

        print("\n" + "#" * 70)
        print(f"FEATURE SET: {feature_set}")
        print(f"Number of features: {X_train.shape[1]}")
        print("#" * 70)

        models = build_models()

        for model_name, model in models.items():

            result = evaluate_model(
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                X_test=X_test,
                y_test=y_test,
                model_name=model_name,
                feature_set=feature_set,
            )

            result["n_features"] = X_train.shape[1]
            all_results.append(result)

    # Save results.
    results_df = pd.DataFrame(all_results)

    results_df = results_df.sort_values(
        by="PR_AUC",
        ascending=False
    )

    results_path = (
        RESULTS_DIR / "baseline_vs_extended.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)

    display_columns = [
        "feature_set",
        "model",
        "n_features",
        "ROC_AUC",
        "PR_AUC",
        "Precision",
        "Recall",
        "F1",
        "threshold",
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 70)
    print("RESULTS SAVED")
    print(results_path)
    print("=" * 70)


if __name__ == "__main__":
    main()
