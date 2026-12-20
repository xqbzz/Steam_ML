
from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from classification_pipeline import (
    load_data,
    prepare_features,
    split_data,
    build_classifier,
)


# ============================================================
# SETTINGS
# ============================================================

THRESHOLD = 0.15791

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("CLASSIFICATION ERROR ANALYSIS")
    print("=" * 70)

    # 1. Load and prepare data
    df = load_data()
    df, X, y = prepare_features(df)

    # 2. Split data using shared pipeline
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = split_data(X, y)

    print("\nDataset loaded.")
    print("Test samples:", len(X_test))
    print("Features:", X_test.shape[1])

    # 3. Train model
    print("\nTraining HistGradientBoosting...")

    model = build_classifier()
    model.fit(X_train, y_train)

    print("Training completed.")

    # 4. Predict probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # 5. Align original data with test indices
    test_df = df.loc[X_test.index].copy()

    test_df["actual"] = y_test
    test_df["predicted"] = predictions
    test_df["probability"] = probabilities

    test_df["error_type"] = "Correct"

    test_df.loc[
        (test_df["actual"] == 0) &
        (test_df["predicted"] == 1),
        "error_type"
    ] = "False Positive"

    test_df.loc[
        (test_df["actual"] == 1) &
        (test_df["predicted"] == 0),
        "error_type"
    ] = "False Negative"

    # 6. Calculate metrics
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions
    ).ravel()

    print("\n" + "=" * 70)
    print("TEST METRICS")
    print("=" * 70)

    print("Threshold:", THRESHOLD)
    print("ROC-AUC:", round(roc_auc_score(y_test, probabilities), 4))
    print(
        "PR-AUC:",
        round(average_precision_score(y_test, probabilities), 4)
    )
    print(
        "Precision:",
        round(precision_score(y_test, predictions, zero_division=0), 4)
    )
    print(
        "Recall:",
        round(recall_score(y_test, predictions, zero_division=0), 4)
    )
    print(
        "F1:",
        round(f1_score(y_test, predictions, zero_division=0), 4)
    )

    # 7. Confusion matrix
    print("\n" + "=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)

    print(f"True Negatives:  {tn:,}")
    print(f"False Positives: {fp:,}")
    print(f"False Negatives: {fn:,}")
    print(f"True Positives:  {tp:,}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Not popular", "Popular"],
            zero_division=0
        )
    )

    # 8. Error statistics
    print("\n" + "=" * 70)
    print("ERROR STATISTICS")
    print("=" * 70)

    print("Total test games:", len(test_df))
    print("Correct predictions:", int((test_df["error_type"] == "Correct").sum()))
    print("False positives:", fp)
    print("False negatives:", fn)

    false_positives = test_df[
        test_df["error_type"] == "False Positive"
    ].copy()

    false_negatives = test_df[
        test_df["error_type"] == "False Negative"
    ].copy()

    print("\nFalse Positive games:", len(false_positives))
    print("False Negative games:", len(false_negatives))

    # 9. Save results
    predictions_path = OUTPUT_DIR / "classification_predictions.csv"
    fp_path = OUTPUT_DIR / "false_positives.csv"
    fn_path = OUTPUT_DIR / "false_negatives.csv"

    test_df.to_csv(
        predictions_path,
        index=False
    )

    false_positives.to_csv(
        fp_path,
        index=False
    )

    false_negatives.to_csv(
        fn_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("FILES SAVED")
    print("=" * 70)

    print(predictions_path)
    print(fp_path)
    print(fn_path)

    print("\nERROR ANALYSIS COMPLETED.")


if __name__ == "__main__":
    main()
