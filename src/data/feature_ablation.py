
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve,
)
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


def best_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    precision = precision[:-1]
    recall = recall[:-1]

    f1 = (
        2 * precision * recall
        / (precision + recall + 1e-12)
    )

    return float(thresholds[np.argmax(f1)])


def evaluate(X_train, X_val, X_test, y_train, y_val, y_test):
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

    model.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    val_prob = model.predict_proba(X_val)[:, 1]
    threshold = best_threshold(y_val, val_prob)

    test_prob = model.predict_proba(X_test)[:, 1]
    predictions = (test_prob >= threshold).astype(int)

    return {
        "threshold": threshold,
        "ROC_AUC": roc_auc_score(y_test, test_prob),
        "PR_AUC": average_precision_score(y_test, test_prob),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
    }


def main():
    print("=" * 70)
    print("TAG COUNT ABLATION EXPERIMENT")
    print("=" * 70)

    # 1. Load and split data
    df = prepare_list_columns(load_data())

    train_idx, val_idx, test_idx = split_data(df)

    train = df.loc[train_idx].copy()
    val = df.loc[val_idx].copy()
    test = df.loc[test_idx].copy()

    y_train = train[TARGET_COLUMN]
    y_val = val[TARGET_COLUMN]
    y_test = test[TARGET_COLUMN]

    print(f"\nTrain: {len(train):,}")
    print(f"Validation: {len(val):,}")
    print(f"Test: {len(test):,}")

    # 2. Create features
    X_train_base, X_val_base, X_test_base, _ = (
        create_base_features(train, val, test)
    )

    (
        X_train_ext,
        X_val_ext,
        X_test_ext,
        tags_encoder,
        categories_encoder,
    ) = create_extended_features(
        train,
        val,
        test,
        (X_train_base, X_val_base, X_test_base)
    )

    tag_columns = [
        f"Tags_list_{x}" for x in tags_encoder.classes_
    ]

    category_columns = [
        f"Categories_list_{x}"
        for x in categories_encoder.classes_
    ]

    all_count_columns = [
        "tags_count",
        "categories_count",
    ]

    base_columns = list(X_train_base.columns)

    # 3. Define experiments
    experiments = {
        "Extended": list(X_train_ext.columns),

        "Without tags_count": [
            col for col in X_train_ext.columns
            if col != "tags_count"
        ],

        "Without tag counts": [
            col for col in X_train_ext.columns
            if col not in all_count_columns
        ],
    }

    datasets = {
        "train": X_train_ext,
        "validation": X_val_ext,
        "test": X_test_ext,
    }

    results = []

    # 4. Train and evaluate
    for experiment, columns in experiments.items():

        print(f"\n{'=' * 65}")
        print(experiment)
        print("=" * 65)

        Xtr = datasets["train"][columns]
        Xval = datasets["validation"][columns]
        Xte = datasets["test"][columns]

        print(f"Features: {len(columns)}")

        metrics = evaluate(
            Xtr,
            Xval,
            Xte,
            y_train,
            y_val,
            y_test
        )

        metrics["experiment"] = experiment
        metrics["n_features"] = len(columns)

        results.append(metrics)

        print(f"PR-AUC:    {metrics['PR_AUC']:.4f}")
        print(f"Precision: {metrics['Precision']:.4f}")
        print(f"Recall:    {metrics['Recall']:.4f}")
        print(f"F1:        {metrics['F1']:.4f}")
        print(f"Threshold: {metrics['threshold']:.4f}")

    # 5. Save results
    results_df = pd.DataFrame(results)

    results_df = results_df[
        [
            "experiment",
            "n_features",
            "ROC_AUC",
            "PR_AUC",
            "Precision",
            "Recall",
            "F1",
            "threshold",
        ]
    ]

    output_dir = OUTPUT_DIR / "feature_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "tag_count_ablation.csv"

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 70)
    print("FINAL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
