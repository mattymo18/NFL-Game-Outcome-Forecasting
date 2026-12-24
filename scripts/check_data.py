import pandas as pd

df = pd.read_parquet(
    "data/raw/games_raw.parquet"
)

print(df.head())

print(df.shape)

print(df.columns.tolist())