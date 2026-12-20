
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)

from classification_pipeline import (
    load_data,
    prepare_features,
    split_data,
    build_classifier,
)


def main():
    # 1. Загрузка данных
    df = load_data()

    # 2. Подготовка признаков и целевой переменной
    df, X, y = prepare_features(df)

    # 3. Разделение на train / validation / test
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = split_data(X, y)

    # 4. Информация о датасете
    print("\n" + "=" * 70)
    print("DATASET INFORMATION")
    print("=" * 70)

    print("Games:", len(df))
    print("Features:", X.shape[1])
    print("Popular games:", int(y.sum()))
    print("Popularity rate:", round(y.mean() * 100, 2), "%")

    print("\nDATA SPLIT")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    print("\nFEATURE COLUMNS")
    print(list(X.columns))

    print("\nTARGET DISTRIBUTION")
    print(y.value_counts())

    # 5. Обучение модели
    print("\n" + "=" * 70)
    print("TRAINING HIST GRADIENT BOOSTING")
    print("=" * 70)

    model = build_classifier()
    model.fit(X_train, y_train)

    print("Training completed.")

    # 6. Получение вероятностей
    val_probabilities = model.predict_proba(X_val)[:, 1]
    test_probabilities = model.predict_proba(X_test)[:, 1]

    # 7. Порог классификации
    threshold = 0.15791

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    # 8. Метрики на validation
    print("\n" + "=" * 70)
    print("VALIDATION METRICS")
    print("=" * 70)

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_val, val_probabilities), 4)
    )

    print(
        "PR-AUC:",
        round(average_precision_score(y_val, val_probabilities), 4)
    )

    print(
        "Precision:",
        round(precision_score(y_val, val_predictions, zero_division=0), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_val, val_predictions, zero_division=0), 4)
    )

    print(
        "F1:",
        round(f1_score(y_val, val_predictions, zero_division=0), 4)
    )

    # 9. Метрики на test
    print("\n" + "=" * 70)
    print("TEST METRICS")
    print("=" * 70)

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_test, test_probabilities), 4)
    )

    print(
        "PR-AUC:",
        round(average_precision_score(y_test, test_probabilities), 4)
    )

    print(
        "Precision:",
        round(precision_score(y_test, test_predictions, zero_division=0), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_test, test_predictions, zero_division=0), 4)
    )

    print(
        "F1:",
        round(f1_score(y_test, test_predictions, zero_division=0), 4)
    )

    print("\nPredicted popular games:", int(test_predictions.sum()))
    print("Actual popular games:", int(y_test.sum()))

    print("\n" + "=" * 70)
    print("PIPELINE TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
