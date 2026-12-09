"""
Author: technoteapot
Date: 12/8/2026
"""

import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from prep import load_processed

class TrainDataset(Dataset):
    def __init__(self, encoded, seq_len, rating_mean, rating_std, length):
        self.movie_ids = [movie_id for movie_id in encoded if len(encoded[movie_id][0]) > seq_len + 1]
        self.encoded  = encoded
        self.seq_len = seq_len
        self.rating_mean = rating_mean
        self.rating_std = rating_std
        self.length = length
        #each movie needs to be weighted on its length, because shorter movies would be over represented
        self.weights = list()
        for id in self.movie_ids:
            self.weights.append(len(self.encoded[id][0]))

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        #pick a random movie
        movie_id = random.choices(self.movie_ids, weights=self.weights)[0]
        #unpack data for that movie
        arr, rating = self.encoded[movie_id]
        #pick a random starting position
        start_position = random.randint(0, len(arr) - self.seq_len - 1)
        #slice the window once
        chunk = arr[start_position : start_position + self.seq_len + 1]
        #split it into input and target
        x = chunk[:-1]
        y = chunk[1:]
        #convert to tensors
        x = torch.from_numpy(x.astype(np.int64))
        y = torch.from_numpy(y.astype(np.int64))
        #normalize the rating
        r = torch.tensor(((rating - self.rating_mean) / self.rating_std), dtype=torch.float32)
        #return the triple
        return (x, y, r)

class EvalDataset(Dataset):
    def __init__(self, encoded, seq_len, rating_mean, rating_std):
        self.movie_ids = [movie_id for movie_id in encoded if len(encoded[movie_id][0]) > seq_len + 1]
        self.encoded = encoded
        self.seq_len = seq_len
        self.rating_mean = rating_mean
        self.rating_std = rating_std
        self.windows = []
        for movie_id in self.movie_ids:
            arr = self.encoded[movie_id][0]
            for start in range(0, len(arr) - self.seq_len, self.seq_len):
                self.windows.append((movie_id, start))

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        movie_id, start = self.windows[idx]
        arr, rating = self.encoded[movie_id]
        #rest is the same as the previous get item:
        chunk = arr[start: start + self.seq_len + 1]
        x = chunk[:-1]
        y = chunk[1:]
        x = torch.from_numpy(x.astype(np.int64))
        y = torch.from_numpy(y.astype(np.int64))
        r = torch.tensor(((rating - self.rating_mean) / self.rating_std), dtype=torch.float32)
        return (x, y, r)




if __name__ == "__main__":
    bundle = load_processed()
    ds = TrainDataset(bundle["train"],  256, bundle["rating_mean"], bundle["rating_std"], 1000)
    print(len(ds))
    print(len(ds.movie_ids))
    print(sum(ds.weights))
    x,y,r = ds.__getitem__(1)
    print(x.shape == y.shape == (256,))
    print((x[1:] == y[:-1]).all())
    # 1. dtype and rating
    print(x.dtype, r)

    # 2. decode check: y should look like x moved one character to the right
    id_to_char = bundle["id_to_char"]
    print(repr("".join(id_to_char[int(i)] for i in x[:150])))
    print(repr("".join(id_to_char[int(i)] for i in y[:150])))

    # 3. rating distribution over many samples
    ratings = [ds[0][2].item() for _ in range(2000)]
    print("rating mean/std:", np.mean(ratings), np.std(ratings))

    # 4. batching
    loader = DataLoader(ds, batch_size=64, num_workers=0)
    bx, by, br = next(iter(loader))
    print(bx.shape, by.shape, br.shape)
    print("=====================TEST EVALDATASET:=========================\n")
    ev = EvalDataset(bundle["val"], 256, bundle["rating_mean"], bundle["rating_std"])
    print("windows:", len(ev))                       # expect roughly 6000

    # determinism: the same index must give the same window every time
    x1, y1, r1 = ev[0]
    x2, y2, r2 = ev[0]
    print("deterministic:", torch.equal(x1, x2))     # expect True

    # shift check on one item
    print("shift ok:", (x1[1:] == y1[:-1]).all().item())   # expect True

    # batching without shuffling
    ev_loader = DataLoader(ev, batch_size=64, shuffle=False, num_workers=0)
    bx, by, br = next(iter(ev_loader))
    print(bx.shape, by.shape, br.shape)              # expect (64,256) (64,256) (64,)