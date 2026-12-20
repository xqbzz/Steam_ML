
# Steam ML — Game Market Intelligence & Recommendation System

A machine learning project focused on analyzing the Steam games market, predicting game popularity, exploring game clusters, and recommending similar games.

## Project Overview

Steam ML combines data analysis, machine learning, and recommendation algorithms to explore the Steam games ecosystem.

The project includes:

- Exploratory Data Analysis (EDA)
- Game popularity classification
- Positive review count regression
- Game clustering and segmentation
- Content-based game recommendation system
- Interactive Streamlit application

## Dataset

The project uses the [FronkonGames/steam-games-dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset) dataset.

It contains information about Steam games, including prices, release dates, genres, tags, platforms, descriptions, and review statistics.

Raw datasets and generated artifacts are not included in this repository.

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
└── src/
    └── data/
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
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
pip install -r requirements.txt
```

## Running the Application

The recommendation application requires generated feature and metadata files:

- `data/processed/recommendations/recommendation_features.npz`
- `data/processed/recommendations/recommendation_metadata.csv`

After preparing these files, run:

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## Machine Learning Experiments

### Classification

Predicts whether a game is popular based on its metadata.

Popularity is defined as having more than 1,000 positive reviews.

### Regression

Predicts the number of positive reviews using a logarithmic target transformation.

### Clustering

Uses K-Means to explore groups of games with similar characteristics.

### Recommendation System

A content-based recommendation engine using:

- Genres
- Tags
- Categories
- Game descriptions
- Numerical features

TF-IDF and cosine similarity are used to identify similar games.

## Recommendation System Evaluation

| Metric | Result |
|---|---:|
| Precision@10 | 0.966 |
| Intra-List Diversity | 0.283 |
| Catalog Coverage | 2.76% |
| Novelty | 11.883 bits |

These metrics are exploratory. Precision@10 is based on metadata similarity rather than actual user preferences.

## Limitations

- Steam metadata does not fully represent real player preferences.
- Review counts are highly skewed.
- Regression models struggle to predict extremely successful games.
- Clustering results are exploratory and show overlapping groups.
- Some features, such as tags and categories, may contain post-release information.

## Project Status

The project is under active development.

Future improvements may include NLP-based description analysis, additional recommendation experiments, and further Streamlit application development.
