"""
Author: technoteapot
Date: 12/8/2026
"""

from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import pickle



#this is living in MovieMaker/methods/rating_lstm, so we know where to go up the directories
DATA_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "cornell" / "cornell movie-dialogs corpus"
PROCESSED_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "processed"
UNK_TOKEN = "<unk>"
EOS_TOKEN = "<eos>"
UNK_ID = 0
EOS_ID = 1

def load_metadata():
    columns = ["movie_id", "titles", "year", "rating", "votes", "genres"]
    df = pd.read_csv( DATA_DIRECTORY / "movie_titles_metadata.txt", sep=r" \+\+\+\$\+\+\+ ", engine="python",
                      header=None, names=columns, encoding="iso-8859-1")
    return df

def load_lines():
    columns = ["line_id", "char_id", "movie_id", "char_name", "text"]
    df = pd.read_csv( DATA_DIRECTORY / "movie_lines.txt", sep=r" \+\+\+\$\+\+\+ ", engine="python",
                      quoting=3, names=columns, header=None, encoding="iso-8859-1")
    #drop lines that have no text, but specifically only the rows that are missing text
    df = df.dropna(subset=["text"])
    return df

def process_lines():
    df = load_lines()
    df["line_num"] = df["line_id"].str[1:].astype(int)
    df = df.sort_values("line_num")
    df["formatted"] = df["char_name"] + ": " + df["text"]
    df = df.dropna(subset=["char_name"])
    dfFormatted = df.groupby("movie_id")["formatted"].apply("\n".join)
    return dfFormatted.to_dict()

def make_splits(meta, texts, seed=0):
    #keep only the movies that have dialogue
    meta = meta[meta["movie_id"].isin(texts.keys())]

    train_ids, val_ids, test_ids = [], [], []

    #handle each rating bucket separately so every split gets all three
    for bucket, group in meta.groupby("bucket"):
        #shuffle this bucket's movies, fixed seed makes it reproducible
        group = group.sample(frac=1, random_state=seed)
        ids = group["movie_id"].tolist()

        n = len(ids)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        train_ids += ids[:n_train]
        val_ids += ids[n_train: n_train + n_val]
        test_ids += ids[n_train + n_val:]
    return train_ids, val_ids, test_ids

def build_vocab(texts, train_ids, min_count=100):
    counts = Counter()
    for movie_id in train_ids:
        counts.update(texts[movie_id])


    kept = []
    for c, n in counts.items():
        if n >= min_count:
            kept.append(c)
    kept = sorted(kept)
    char_to_id = {UNK_TOKEN: UNK_ID, EOS_TOKEN: EOS_ID}
    for i, c in enumerate(kept):
        char_to_id[c] = i + 2  # real characters start at id 2
    id_to_char = {i: c for c, i in char_to_id.items()}

    return char_to_id, id_to_char

def encode(text, char_to_id):
    encoded_movie = list()
    #iterate through the movie
    for c in text:
        encoded_movie.append(char_to_id.get(c, UNK_ID))
    encoded_movie.append(EOS_ID)
    return encoded_movie

def build_encoded(texts, meta, ids, char_to_id):
    #make a dictionary to easily reference a movie's rating
    #zip and the indexing will just grab the relevant data from meta
    rating_of = dict(zip(meta["movie_id"], meta["rating"]))
    #the encoded movie, tokenized
    encoded  = dict()
    #build the encoded dictionary, with the rating associated
    for movie_id in ids:
        #get the movie text
        movie_text = texts[movie_id]
        #convert the movie text into tokenized numbers so that the computer can digest it
        id_list = encode(movie_text, char_to_id)
        #this is for optimization, so that each entry doesn't take as much memory
        arr = np.array(id_list, dtype=np.int16)
        #encoded[movie id] = encoded ints, movie rating
        encoded[movie_id] = (arr, rating_of[movie_id])

    return encoded

def add_buckets(meta):
    meta["bucket"] = pd.qcut(meta["rating"], q=3, labels=[0, 1, 2])
    return meta

def save_processed(train_enc, val_enc, test_enc, char_to_id, id_to_char, rating_mean, rating_std):
    #exist ok means it's fine if it's already there
    PROCESSED_DIRECTORY.mkdir(parents=True, exist_ok=True)
    #make a small dictionary that contains the large encoded values and other data for it
    bundle = dict()
    bundle["train"] = train_enc
    bundle["val"] = val_enc
    bundle["test"] = test_enc
    bundle["char_to_id"] = char_to_id
    bundle["id_to_char"] = id_to_char
    bundle["rating_mean"] = float(rating_mean)
    bundle["rating_std"] = float(rating_std)
    #now use pickle (lol) to save all that to a file. wb means write binary, rb meand read binary
    with open(PROCESSED_DIRECTORY / "dataset.pkl", "wb") as f:
        pickle.dump(bundle, f)
    #now it's been saved

#load the processed data file
def load_processed():
    with open(PROCESSED_DIRECTORY / "dataset.pkl", "rb") as f:
        bundle = pickle.load(f)
    return bundle

if __name__ == "__main__":
    print("=========================TEST LOAD_METADATA():==================\n")
    meta = load_metadata()
    print(meta.head())
    print(meta["rating"].describe())
    meta["bucket"] = pd.qcut(meta["rating"], q=3, labels=[0, 1, 2])
    print(meta["bucket"].value_counts())
    print(meta.groupby("bucket")["rating"].agg(["min", "max", "count"]))
    print("=========================TEST LOAD_LINES():===================\n")
    lines = load_lines()
    print(lines.shape)  # (rows, 5)
    print(lines.head())
    print(lines["text"].str.len().describe())
    print("=======================TEST PROCESS_LINES():==================\n")
    texts = process_lines()
    print(len(texts))  # expect ~617
    print(sum(len(t) for t in texts.values()))  # expect roughly 10 million
    first_id = next(iter(texts))
    print(texts[first_id][:500])  # should read like a conversation
    print("=====================TEST MAKE_SPLITS:=========================\n")
    meta = add_buckets(load_metadata())
    texts = process_lines()
    train_ids, val_ids, test_ids = make_splits(meta, texts)
    print(len(train_ids), len(val_ids), len(test_ids))
    # check that each split has all three buckets
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        print(name, meta[meta["movie_id"].isin(ids)]["bucket"].value_counts().sort_index().tolist())

    print("=====================TEST BUILD_VOCAB:=========================\n")
    char_to_id, id_to_char = build_vocab(texts, train_ids)
    print("vocab size:", len(char_to_id))   # expect roughly 80 to 100

    counts = Counter()
    for movie_id in train_ids:
        counts.update(texts[movie_id])
    dropped = [c for c, n in counts.items() if n < 100]
    print(len(dropped), "dropped:", dropped)
    print("rarest kept:", sorted((n, c) for c, n in counts.items() if n >= 100)[:10])
    print("========================TEST ENCODE:==============================\n")
    ids = encode("Hi!", char_to_id)
    print(ids)
    print(len(ids) == 4)  # len(text) + 1
    print(ids[-1] == char_to_id["<eos>"])
    print(encode("café", char_to_id))  # é should show up as 0
    print("".join(id_to_char[i] for i in encode("Hi!", char_to_id)))  # Hi!<eos>

    print("=====================TEST BUILD_ENCODED:=======================\n")
    train_enc = build_encoded(texts, meta, train_ids, char_to_id)
    val_enc = build_encoded(texts, meta, val_ids, char_to_id)
    test_enc = build_encoded(texts, meta, test_ids, char_to_id)

    #one entry per movie in each split
    print(len(train_enc) == len(train_ids),
          len(val_enc) == len(val_ids),
          len(test_enc) == len(test_ids))

    #inspect one entry
    first = train_ids[0]
    arr, rating = train_enc[first]
    print(arr.dtype, rating, len(arr) == len(texts[first]) + 1)

    #total encoded characters per split
    for name, enc in [("train", train_enc), ("val", val_enc), ("test", test_enc)]:
        print(name, sum(len(a) for a, r in enc.values()))

    #rating normalization stats (training movies only), save these for later
    train_ratings = [r for a, r in train_enc.values()]
    rating_mean = np.mean(train_ratings)
    rating_std = np.std(train_ratings)
    print("rating mean/std:", rating_mean, rating_std)

    #decode round trip on the first 300 characters
    decoded = "".join(id_to_char[int(i)] for i in arr[:300])
    print(decoded == texts[first][:300])
    print(decoded[:200])

    #fraction of <unk> in train
    total_chars = sum(len(a) for a, r in train_enc.values())
    unk_count = sum(int((a == UNK_ID).sum()) for a, r in train_enc.values())
    print("unk fraction:", unk_count / total_chars)

    print("=====================TEST SAVE/LOAD:===========================\n")
    save_processed(train_enc, val_enc, test_enc, char_to_id, id_to_char, rating_mean, rating_std)
    bundle = load_processed()
    print(len(bundle["train"]) == len(train_ids))
    print(bundle["rating_mean"], bundle["rating_std"])
    print(len(bundle["char_to_id"]))

