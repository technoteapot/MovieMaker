"""
Author: technoteapot
Date: 12/8/2026
"""


from pathlib import Path
import pandas as pd

#this is living in MovieMaker/methods/rating_lstm, so we know where to go up the directories
DATA_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "cornell" / "cornell movie-dialogs corpus"

def load_metadata():
    columns = ["movie_id", "titles", "year", "rating", "votes", "genres"]
    df = pd.read_csv( DATA_DIRECTORY / "movie_titles_metadata.txt", sep=r" \+\+\+\$\+\+\+ ", engine="python",
                      header=None, names=columns, encoding="iso-8859-1")
    return df

if __name__ == "__main__":
    meta = load_metadata()
    print(meta.head())
    print(meta["rating"].describe())
    meta["bucket"] = pd.qcut(meta["rating"], q=3, labels=[0, 1, 2])
    print(meta["bucket"].value_counts())
    print(meta.groupby("bucket")["rating"].agg(["min", "max", "count"]))