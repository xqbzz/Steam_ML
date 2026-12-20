import pandas as pd

path = "data/processed/clustering_k5/games_with_clusters_k5.csv"

df = pd.read_csv(path, low_memory=False)

outliers = df[df["cluster"] == 4]

columns = [
    "AppID",
    "Name",
    "Price",
    "DLC count",
    "Genres",
    "Tags",
]

print(outliers[columns].to_string(index=False))