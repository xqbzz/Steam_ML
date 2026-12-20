# Steam ML — Game Market Intelligence & Recommendation System

<p align="center">
  <strong>An end-to-end Machine Learning project for analyzing the Steam games market, predicting game popularity, discovering market segments, and recommending similar games.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" />
  <img src="https://img.shields.io/badge/ML-Scikit--learn-orange?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Data-Pandas-150458?logo=pandas" />
  <img src="https://img.shields.io/badge/App-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Status-Active%20Development-success" />
</p>

---

## Project Overview

**Steam ML** combines data analysis, machine learning, and recommendation algorithms to explore the Steam games ecosystem.

The main objective is to develop an intelligent system for discovering games, analyzing market trends, predicting game popularity, and recommending similar titles.

The project includes:

- Exploratory Data Analysis (EDA)
- Game popularity classification
- Positive review count regression
- Game clustering and market segmentation
- Content-based game recommendation system
- Interactive Streamlit application

## Key Metrics

| Metric | Result |
|---|---:|
| Games analyzed | 156,468 |
| Original dataset features | 46 |
| Classification ROC-AUC | **0.9712** |
| Classification F1-score | **0.6302** |
| Selected clusters | 4 |
| Recommendation features | 50,576 |
| Recommendation matrix sparsity | 99.747% |

*Results are based on specific experimental configurations. See the sections below for evaluation details and limitations.*

---

## Dataset

The project uses the [FronkonGames/steam-games-dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) dataset.

It contains information about Steam games, including:

- Game names and AppIDs
- Release dates
- Prices and required age
- Genres and tags
- Supported platforms
- Game descriptions
- Positive and negative reviews

The original dataset contains 156,468 records and 46 columns.

Raw datasets and generated artifacts are not included in this repository.

---

## Technologies

- Python 3.12
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn
- SHAP
- Streamlit
- Joblib

---

## Project Structure

```text
Steam_ML/
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   └── figures/
│       ├── clustering/
│       └── clustering_k5/
└── src/
    └── data/
```

---

## Machine Learning Experiments

### 1. Classification — Game Popularity Prediction

The classification task predicts whether a game is popular based on its metadata.

Popularity is defined as having more than 1,000 positive reviews.

Several models and feature configurations were evaluated, including Logistic Regression, Random Forest, and HistGradientBoosting.

**Best extended model: HistGradientBoosting**

| Metric | Result |
|---|---:|
| ROC-AUC | **0.9712** |
| PR-AUC | **0.6823** |
| F1-score | **0.6302** |

Extended features include tags, categories, and description-related characteristics.

Ablation experiments showed that tags provide substantial additional predictive information.

**Restricted pre-release proxy experiment**

| Metric | Result |
|---|---:|
| ROC-AUC | 0.7786 |
| PR-AUC | 0.2254 |
| F1-score | 0.2665 |

This experiment uses a more restricted feature set, including genre, price, and required age. It is not yet a fully validated historical pre-release forecasting model.

### 2. Regression — Positive Review Prediction

The regression task predicts the number of positive reviews using a logarithmic target transformation:

`log1p(Positive)`

**HistGradientBoosting results:**

| Metric | Result |
|---|---:|
| MAE (log scale) | 1.1288 |
| RMSE (log scale) | 1.7080 |
| R² (log scale) | 0.4553 |
| MAE (original scale) | ~1,028 |
| RMSE (original scale) | ~45,965 |
| R² (original scale) | ~-0.0004 |

The model captures part of the variation in log-transformed review counts, but struggles with extremely popular games.

### 3. Clustering — Market Segmentation

K-Means clustering is used to explore groups of games with similar characteristics.

The selected configuration uses four clusters.

| Metric | Result |
|---|---:|
| Number of clusters | 4 |
| Silhouette Score | 0.1227 |
| Davies-Bouldin Index | 1.9326 |
| Calinski-Harabasz Index | 18,264.89 |

**Identified market segments:**

| Cluster | Games | Share | Profile |
|---|---:|---:|---|
| 1 | 1,334 | 0.85% | Mature action and RPG games |
| 2 | 74,035 | 47.32% | Mainstream paid games |
| 3 | 29,932 | 19.13% | Cross-platform indie and niche games |
| 4 | 51,166 | 32.70% | Free-to-play and online games |

The relatively low Silhouette Score indicates overlapping clusters. These results should be interpreted as exploratory market segments rather than strictly separated categories.

---

## Recommendation System

The project includes a content-based recommendation engine designed to identify similar Steam games.

### Features

- Genres
- Tags
- Categories
- Game descriptions
- Numerical characteristics

### Methodology

- TF-IDF vectorization
- Weighted feature combination
- Sparse feature matrices
- Cosine similarity
- Nearest Neighbors

### Recommendation System Evaluation

| Metric | Result |
|---|---:|
| Precision@10 | 0.966 |
| Intra-List Diversity | 0.2833 |
| Catalog Coverage | 2.76% |
| Novelty | 11.883 bits |

Evaluation was performed on a sample of 500 query games.

**Evaluation limitation:** Precision@10 is based on metadata similarity rather than actual user preferences. It should not be interpreted as a direct measure of user satisfaction.

The recommendation system supports searching by game name or AppID and retrieving similar games.

---

## Visualizations

### Market Segmentation

**K-Means clustering visualization**

![Cluster visualization](reports/figures/clustering/clusters_visualization.png)

**Cluster selection and evaluation**

<p align="center">
  <img src="reports/figures/clustering/elbow_method.png" width="48%" />
  <img src="reports/figures/clustering/silhouette_scores.png" width="48%" />
</p>

**Cluster profiles**

<p align="center">
  <img src="reports/figures/clustering/profiles/cluster_sizes.png" width="48%" />
  <img src="reports/figures/clustering/profiles/cluster_price_distribution.png" width="48%" />
</p>

### Clustering Experiments

Comparison of four- and five-cluster configurations.

<p align="center">
  <img src="reports/figures/clustering_k5/k4_vs_k5_metrics.png" width="48%" />
  <img src="reports/figures/clustering_k5/k4_vs_k5_cluster_sizes.png" width="48%" />
</p>

---

## Installation

Clone the repository:

```bash
git clone https://github.com/xqbzz/Steam_ML.git
cd Steam_ML
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

---

## Running the Application

The recommendation application requires generated feature and metadata files:

- `data/processed/recommendations/recommendation_features.npz`
- `data/processed/recommendations/recommendation_metadata.csv`

These generated artifacts are excluded from Git because of their size.

After preparing the required files, run:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal:

`http://localhost:8501`

---

## Limitations

- Steam metadata does not fully represent actual player preferences or sales.
- Review counts are highly skewed and are only an indirect indicator of popularity.
- Regression models struggle to predict extremely successful games.
- Clustering results are exploratory and show overlapping groups.
- Tags and categories may contain post-release information.
- The restricted pre-release experiment is not a fully validated historical forecasting setup.
- Recommendation metrics rely on metadata proxies rather than real user feedback.

---

## Future Development

Planned improvements:

- NLP-based game description analysis.
- Semantic search using text embeddings.
- Additional recommendation experiments.
- Improved recommendation diversity and catalog coverage.
- Hybrid recommendation approaches.
- More rigorous temporal validation.
- Further Streamlit application development.

---

## Project Status

**Active Development**

Steam ML is an evolving portfolio project focused on Machine Learning, Data Science, and intelligent game discovery within the Steam ecosystem.

---

## Author

**GitHub:** [@xqbzz](https://github.com/xqbzz)

*Machine Learning · Data Science · Python · Recommendation Systems*
