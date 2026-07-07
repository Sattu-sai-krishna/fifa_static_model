

import pandas as pd

DATA_PATH = "data/raw/fifa_players.csv"

COLUMN_RENAME_MAP = {}


def load_data(path: str = DATA_PATH):
    df = pd.read_csv(path)

    if COLUMN_RENAME_MAP:
        df = df.rename(columns=COLUMN_RENAME_MAP)

    # Basic cleaning
    df = df.dropna(subset=["overall"])

    # Real datasets sometimes give multi-position strings like "ST, CF" -
    # keep only the first listed position
    if df["position"].astype(str).str.contains(",").any():
        df["position"] = df["position"].astype(str).str.split(",").str[0].str.strip()

    return df.reset_index(drop=True)


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df.dtypes)
