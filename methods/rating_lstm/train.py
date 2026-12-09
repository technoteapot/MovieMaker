"""
Author: technoteapot
Date: 12/8/2026
"""

import torch, torch.nn as nn
from torch.utils.data import DataLoader
from prep import load_processed
from dataset import TrainDataset
from model import RatingLSTM

if __name__ == "__main__":
    #select the device to run the learning off of
    device = "cuda" if torch.cuda.is_available() else "cpu"
    #get everything ready
    bundle = load_processed()
    ds = TrainDataset(bundle["train"], 256, bundle["rating_mean"], bundle["rating_std"], 100000)
    loader = DataLoader(ds, batch_size=64, num_workers=0)
    #make the model
    model = RatingLSTM(vocab_size=len(bundle["char_to_id"])).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    #build the data for learning
    V = len(bundle["char_to_id"])
    x, y, r = next(iter(loader))
    x, y, r = x.to(device), y.to(device), r.to(device)

    for step in range(201):
        optimizer.zero_grad()
        logits, _ = model(x, r)
        loss  = loss_fn(logits.reshape(-1, V), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 20 == 0:
            print("Step number: ", step, "loss: ", loss.item())