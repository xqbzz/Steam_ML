
import ast
import re
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import hstack, save_npz
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer


# ============================================================
# CONFIG
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR / "data" / "processed" /
    "recommendations" / "recommendation_dataset.csv"
)

OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "recommendations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = ROOT_DIR / "models" / "recommendations"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Веса блоков признаков.
# Позже проверим их влияние на качество рекомендаций.
WEIGHTS = {
    "genres": 1.2,
    "tags": 1.4,
    "categories": 0.7,
    "description": 0.8,
    "numeric": 0.25,
}


# ============================================================
# HELPERS
# ============================================================

def parse_list(value):
    """Преобразование строкового списка в Python list."""

    if pd.isna(value):
        return []

    value = str(value).strip()

    if not value:
        return []

    # Формат: "['Action', 'Indie']"
    if value.startswith("[") and value.endswith("]"):
        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, list):
                return [
                    str(item).strip()
                    for item in parsed
                    if str(item).strip()
                ]
        except (ValueError, SyntaxError):
            pass

    # Формат: "Action, Indie, RPG"
    return [
        item.strip().strip("'\"")
        for item in value.split(",")
        if item.strip()
    ]


def clean_description(value):
    """Базовая очистка игрового описания."""

    if pd.isna(value):
        return ""

    text = str(value).lower()

    # HTML-теги
    text = re.sub(r"<[^>]+>", " ", text)

    # URL
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Лишние пробелы
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def encode_multilabel(values, name):
    """Multi-Hot Encoding + TF-IDF weighting."""

    encoder = MultiLabelBinarizer()

    encoded = encoder.fit_transform(values)

    transformer = TfidfTransformer()
    weighted = transformer.fit_transform(encoded)

    print(
        f"{name}: {weighted.shape[1]} features"
    )

    return weighted, encoder, transformer


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("BUILDING RECOMMENDATION FEATURES")
print("=" * 65)

df = pd.read_csv(DATA_PATH, low_memory=False)

# Удаляем только игры без названия.
df = df.dropna(subset=["Name"]).copy()
df = df.reset_index(drop=True)

print(f"\nDataset shape: {df.shape}")

# ============================================================
# PREPROCESS LIST FEATURES
# ============================================================

print("\nPREPARING CATEGORICAL FEATURES")

for column in ["Genres", "Tags", "Categories"]:
    df[column] = df[column].apply(parse_list)

genres_matrix, genres_encoder, genres_tfidf = (
    encode_multilabel(df["Genres"], "Genres")
)

tags_matrix, tags_encoder, tags_tfidf = (
    encode_multilabel(df["Tags"], "Tags")
)

categories_matrix, categories_encoder, categories_tfidf = (
    encode_multilabel(df["Categories"], "Categories")
)

# ============================================================
# TEXT FEATURES
# ============================================================

print("\nVECTORIZING DESCRIPTIONS")

df["clean_description"] = (
    df["About the game"].apply(clean_description)
)

text_vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    stop_words="english",
    sublinear_tf=True,
    dtype=np.float32,
)

description_matrix = text_vectorizer.fit_transform(
    df["clean_description"]
)

print(
    f"Description features: "
    f"{description_matrix.shape[1]}"
)

# ============================================================
# NUMERIC FEATURES
# ============================================================

print("\nPREPARING NUMERIC FEATURES")

numeric = pd.DataFrame({
    "log_price": np.log1p(
        pd.to_numeric(df["Price"], errors="coerce")
    ),
    "required_age": pd.to_numeric(
        df["Required age"], errors="coerce"
    ),
})

numeric = numeric.replace(
    [np.inf, -np.inf], np.nan
)

numeric = numeric.fillna(numeric.median())

scaler = StandardScaler()

numeric_matrix = scaler.fit_transform(
    numeric
).astype(np.float32)

from scipy.sparse import csr_matrix

numeric_matrix = csr_matrix(numeric_matrix)

print(f"Numeric features: {numeric_matrix.shape[1]}")

# ============================================================
# COMBINE FEATURE BLOCKS
# ============================================================

print("\nCOMBINING FEATURE BLOCKS")

feature_matrix = hstack([
    genres_matrix * WEIGHTS["genres"],
    tags_matrix * WEIGHTS["tags"],
    categories_matrix * WEIGHTS["categories"],
    description_matrix * WEIGHTS["description"],
    numeric_matrix * WEIGHTS["numeric"],
], format="csr", dtype=np.float32)

feature_matrix.eliminate_zeros()

print(f"\nFinal matrix shape: {feature_matrix.shape}")
print(f"Non-zero elements: {feature_matrix.nnz:,}")
print(f"Sparsity: {1 - feature_matrix.nnz / (feature_matrix.shape[0] * feature_matrix.shape[1]):.6%}")

# ============================================================
# SAVE ARTIFACTS
# ============================================================

print("\nSAVING ARTIFACTS")

save_npz(
    OUTPUT_DIR / "recommendation_features.npz",
    feature_matrix
)

metadata = df[
    ["AppID", "Name", "Genres", "Tags", "Categories", "Price"]
].copy()

# Для CSV сохраняем списки как строки.
for column in ["Genres", "Tags", "Categories"]:
    metadata[column] = metadata[column].apply(
        lambda values: ", ".join(values)
    )

metadata.to_csv(
    OUTPUT_DIR / "recommendation_metadata.csv",
    index=False
)

artifacts = {
    "genres_encoder": genres_encoder,
    "genres_tfidf": genres_tfidf,
    "tags_encoder": tags_encoder,
    "tags_tfidf": tags_tfidf,
    "categories_encoder": categories_encoder,
    "categories_tfidf": categories_tfidf,
    "text_vectorizer": text_vectorizer,
    "numeric_scaler": scaler,
    "weights": WEIGHTS,
}

joblib.dump(
    artifacts,
    MODEL_DIR / "recommendation_artifacts.joblib"
)

print("\nSaved:")
print(OUTPUT_DIR / "recommendation_features.npz")
print(OUTPUT_DIR / "recommendation_metadata.csv")
print(MODEL_DIR / "recommendation_artifacts.joblib")

print("\nFEATURE BUILDING COMPLETED")
