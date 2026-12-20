
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ============================================================
# SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"

REFERENCE_DATE = pd.Timestamp("2026-12-20")
POPULARITY_THRESHOLD = 1000
RANDOM_STATE = 42

BACKGROUND_SIZE = 50
SAMPLE_SIZE = 300

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading dataset...")

columns = [
    "AppID",
    "Release date",
    "Windows",
    "Mac",
    "Linux",
    "Price",
    "Genres",
    "Positive",
]

df = pd.read_csv(DATA_PATH, usecols=columns)

print(f"Loaded games: {len(df):,}")


# ============================================================
# 2. PREPARE FEATURES
# ============================================================

print("\nPreparing features...")

df["Release date"] = pd.to_datetime(
    df["Release date"],
    format="%b %d, %Y",
    errors="coerce"
)

df = df.dropna(subset=["Release date"])
df = df[df["Release date"] <= REFERENCE_DATE].copy()

# Game age
age_days = (REFERENCE_DATE - df["Release date"]).dt.days

df["age_group"] = pd.cut(
    age_days,
    bins=[-1, 183, 365, 730, 1825, np.inf],
    labels=[
        "Under 6 months",
        "6-12 months",
        "1-2 years",
        "2-5 years",
        "Over 5 years",
    ]
)

# Price
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["Price"] = df["Price"].fillna(df["Price"].median())
df["log_price"] = np.log1p(df["Price"])

# Platforms
platform_columns = ["Windows", "Mac", "Linux"]

for col in platform_columns:
    df[col] = df[col].fillna(False).astype(int)

df["platform_count"] = df[platform_columns].sum(axis=1)

# Age categories
age_categories = [
    "Over 5 years",
    "2-5 years",
    "1-2 years",
    "6-12 months",
    "Under 6 months",
]

df["age_group"] = pd.Categorical(
    df["age_group"],
    categories=age_categories,
    ordered=True
)

age_features = pd.get_dummies(
    df["age_group"],
    prefix="age",
    drop_first=True,
    dtype=int
)

# Genres
def parse_genres(value):
    if pd.isna(value) or str(value).strip() == "":
        return ["Unknown genre"]

    genres = [
        genre.strip()
        for genre in str(value).split(",")
        if genre.strip()
    ]

    return genres if genres else ["Unknown genre"]


genre_lists = df["Genres"].apply(parse_genres)

mlb = MultiLabelBinarizer()

genre_features = pd.DataFrame(
    mlb.fit_transform(genre_lists),
    columns=mlb.classes_,
    index=df.index
)

# Combine features
X = pd.concat(
    [
        df[["log_price", "platform_count"]],
        age_features,
        genre_features,
    ],
    axis=1
)

y = (df["Positive"] > POPULARITY_THRESHOLD).astype(int)

print(f"Games: {len(X):,}")
print(f"Features: {X.shape[1]}")
print(f"Popular games: {y.sum():,}")
print(f"Popularity rate: {y.mean():.2%}")


# ============================================================
# 3. DATA SPLIT
# ============================================================

print("\nSplitting dataset...")

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train_val
)

print(f"Train: {len(X_train):,}")
print(f"Validation: {len(X_val):,}")
print(f"Test: {len(X_test):,}")


# ============================================================
# 4. TRAIN MODEL
# ============================================================

print("\nTraining HistGradientBoosting...")

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), ["log_price", "platform_count"]),
    ],
    remainder="passthrough"
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.08,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                early_stopping=True,
                random_state=RANDOM_STATE
            )
        )
    ]
)

start_time = time.time()
model.fit(X_train, y_train)

print(f"Training time: {time.time() - start_time:.2f} seconds")


# ============================================================
# 5. SELECT BACKGROUND AND TEST SAMPLES
# ============================================================

print("\nPreparing SHAP samples...")

background = X_train.sample(
    n=min(BACKGROUND_SIZE, len(X_train)),
    random_state=RANDOM_STATE
)

X_sample = X_test.sample(
    n=min(SAMPLE_SIZE, len(X_test)),
    random_state=RANDOM_STATE
)

print(f"Background samples: {len(background)}")
print(f"Explained games: {len(X_sample)}")


# ============================================================
# 6. CREATE SHAP EXPLAINER
# ============================================================

print("\nCreating PermutationExplainer...")

def predict_positive_probability(data):
    """
    Return the probability of the positive class.
    SHAP may pass either a DataFrame or a NumPy array.
    """

    if isinstance(data, pd.DataFrame):
        input_data = data
    else:
        input_data = pd.DataFrame(
            data,
            columns=X_train.columns
        )

    return model.predict_proba(input_data)[:, 1]


explainer = shap.PermutationExplainer(
    predict_positive_probability,
    background
)


# ============================================================
# 7. CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")
print("This may take some time.")

start_time = time.time()

shap_values = explainer(
    X_sample,
    max_evals=2 * X.shape[1] + 1
)

shap_time = time.time() - start_time

print(f"SHAP calculation time: {shap_time:.2f} seconds")


# ============================================================
# 8. GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\nCalculating global feature importance...")

mean_abs_shap = np.abs(shap_values.values).mean(axis=0)

shap_importance = pd.DataFrame({
    "feature": X_sample.columns,
    "mean_abs_shap": mean_abs_shap
})

shap_importance = shap_importance.sort_values(
    "mean_abs_shap",
    ascending=False
).reset_index(drop=True)

shap_importance["rank"] = np.arange(
    1,
    len(shap_importance) + 1
)

csv_path = OUTPUT_DIR / "shap_importance.csv"

shap_importance.to_csv(
    csv_path,
    index=False
)

print(f"CSV saved: {csv_path}")


# ============================================================
# 9. SHAP BAR PLOT
# ============================================================

print("\nCreating SHAP bar plot...")

plt.figure()

shap.plots.bar(
    shap_values,
    max_display=20,
    show=False
)

plt.title("SHAP Feature Importance — HistGradientBoosting")
plt.tight_layout()

bar_path = OUTPUT_DIR / "shap_bar.png"

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 10. SHAP BEESWARM PLOT
# ============================================================

print("Creating SHAP beeswarm plot...")

plt.figure()

shap.plots.beeswarm(
    shap_values,
    max_display=20,
    show=False
)

plt.title("SHAP Summary Plot — HistGradientBoosting")
plt.tight_layout()

beeswarm_path = OUTPUT_DIR / "shap_beeswarm.png"

plt.savefig(
    beeswarm_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("TOP 20 SHAP FEATURES")
print("=" * 75)

print(
    shap_importance.head(20)[
        ["rank", "feature", "mean_abs_shap"]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("SHAP ANALYSIS COMPLETED")
print("=" * 75)

print(f"SHAP calculation time: {shap_time:.2f} seconds")
print(f"CSV: {csv_path}")
print(f"Bar plot: {bar_path}")
print(f"Beeswarm: {beeswarm_path}")
