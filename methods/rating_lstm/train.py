"""
Author: technoteapot
Date: 12/8/2026
"""
import time
import pickle
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from prep import load_processed
from dataset import TrainDataset, EvalDataset
from model import RatingLSTM

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

def evaluate(model, loader, loss_fn, device, V):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for x, y, r in loader:
            #move everything onto the gpu cuda
            x = x.to(device)
            y = y.to(device)
            r = r.to(device)
            logits, _ = model(x,r)
            loss = loss_fn(logits.reshape(-1, V), y.reshape(-1))
            total += loss.item()
            count += 1
    model.train()
    return total / count

def train_model(seqLength, patience, steps, checkinSteps, dropout):
    SEQUENCE_LENGTH = seqLength
    PATIENCE = patience
    STEPS = steps
    CHECKIN_STEPS = checkinSteps
    DROPOUT = dropout

    t0 = time.time()
    lastCheckpointTime = t0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    bundle = load_processed()
    V = len(bundle["char_to_id"])

    ds = TrainDataset(bundle["train"], SEQUENCE_LENGTH, bundle["rating_mean"], bundle["rating_std"], 100000)
    loader = DataLoader(ds, batch_size=64, num_workers=0)

    # validation data: fixed windows, no shuffling
    ev = EvalDataset(bundle["val"], SEQUENCE_LENGTH, bundle["rating_mean"], bundle["rating_std"])
    val_loader = DataLoader(ev, batch_size=64, shuffle=False, num_workers=0)

    model = RatingLSTM(vocab_size=V, dropout=DROPOUT).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

    # check: untrained model should score about ln(92) = 4.52
    val_loss = evaluate(model, val_loader, loss_fn, device, V)
    print("untrained val loss:", val_loss)

    # real actual training time:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=PATIENCE)

    """#get the best value found so far
    best_path = CKPT_DIR / "best.pt"
    if best_path.exists():
        prev = torch.load(best_path, map_location="cpu")
        best_val = prev["val_loss"]
        print("existing best val loss:", best_val)
        del prev  # free the loaded weights
    else:
        best_val = float("inf")
"""
    best_val = float("inf")
    history = []
    running = 0.0
    total_steps = STEPS
    eval_every = CHECKIN_STEPS
    train_iter = iter(loader)

    for step in range(1, total_steps + 1):
        try:
            x, y, r = next(train_iter)
        except StopIteration:
            train_iter = iter(loader)
            x, y, r = next(train_iter)
        x = x.to(device)
        y = y.to(device)
        r = r.to(device)
        optimizer.zero_grad()
        logits, _ = model(x, r)
        loss = loss_fn(logits.reshape(-1, V), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += loss.item()
        if step % eval_every == 0:
            train_loss = running / eval_every
            running = 0.0
            val_loss = evaluate(model, val_loader, loss_fn, device, V)
            scheduler.step(val_loss)
            history.append((step, train_loss, val_loss))
            with open(CKPT_DIR / "history.pkl", "wb") as f:
                pickle.dump(history, f)
            # time tracking stuff
            totalSecondsElapsed = time.time() - t0
            totalMinutesElapsed = int(totalSecondsElapsed / 60)
            print("total time elapsed: ", totalMinutesElapsed, " minutes ",
                  totalSecondsElapsed - (totalMinutesElapsed * 60), " seconds")
            # time since last checkpoint:
            checkpointTime = time.time() - lastCheckpointTime
            checkPointMinutes = int(checkpointTime / 60)
            checkPointSeconds = checkpointTime - (checkPointMinutes * 60)
            print("time since last checkpoint: ", checkPointMinutes, " minutes ", checkPointSeconds, " seconds")
            lastCheckpointTime = time.time()
            print("Step: ", step, " train_loss: ", train_loss, " val_loss: ", val_loss, " optimizer: ",
                  optimizer.param_groups[0]["lr"], "\n===============================")
            if val_loss < best_val:
                #print("|||||/\||||||||||||/\|||||BEST LOSS FOUND |||||||||/\|||||||||||||/\|||||||||")

                best_val = val_loss
                torch.save({
                    "model": model.state_dict(), "step": step,
                    "val_loss": val_loss, "config": {
                        "vocab_size": V, "seq_len": SEQUENCE_LENGTH, "rating_mean": bundle["rating_mean"],
                        "rating_std": bundle["rating_std"],
                        "embed_dim": 64, "rating_dim": 16, "hidden_size": 512, "num_layers": 2, "dropout": DROPOUT,
                    },
                }, CKPT_DIR / "best.pt")

    print("done")
    torch.cuda.synchronize()
if __name__ == "__main__":
    #quick parameters that can be changed to modify runs
    print("===========================================================\n"
          "256 window, 4 patience, 10000 steps, 250 checkin steps, 0.2 dropout"
          "\n===============================================================")
    train_model(256, 4, 10000, 250, 0.2)



    """
    SEQUENCE_LENGTH = 256
    PATIENCE = 5
    STEPS = 10000
    CHECKIN_STEPS = 300
    DROPOUT = 0.2

    t0 = time.time()
    lastCheckpointTime = t0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    bundle = load_processed()
    V = len(bundle["char_to_id"])

    ds = TrainDataset(bundle["train"], SEQUENCE_LENGTH, bundle["rating_mean"], bundle["rating_std"], 100000)
    loader = DataLoader(ds, batch_size=64, num_workers=0)

    # validation data: fixed windows, no shuffling
    ev = EvalDataset(bundle["val"], SEQUENCE_LENGTH, bundle["rating_mean"], bundle["rating_std"])
    val_loader = DataLoader(ev, batch_size=64, shuffle=False, num_workers=0)

    model = RatingLSTM(vocab_size=V, dropout=DROPOUT).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

    # check: untrained model should score about ln(92) = 4.52
    val_loss = evaluate(model, val_loader, loss_fn, device, V)
    print("untrained val loss:", val_loss)

    #real actual training time:
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=PATIENCE)
    best_val = float("inf")
    history = []
    running = 0.0
    total_steps = STEPS
    eval_every = CHECKIN_STEPS
    train_iter = iter(loader)

    for step in range(1, total_steps + 1):
        try: x, y, r = next(train_iter)
        except StopIteration:
            train_iter = iter(loader)
            x, y, r = next(train_iter)
        x = x.to(device)
        y = y.to(device)
        r = r.to(device)
        optimizer.zero_grad()
        logits, _ = model(x, r)
        loss = loss_fn(logits.reshape(-1, V), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += loss.item()
        if step % eval_every == 0:
            train_loss = running / eval_every
            running = 0.0
            val_loss = evaluate(model, val_loader, loss_fn, device, V)
            scheduler.step(val_loss)
            history.append((step, train_loss, val_loss))
            with open(CKPT_DIR / "history.pkl", "wb") as f:
                pickle.dump(history, f)
            #time tracking stuff
            totalSecondsElapsed = time.time() - t0
            totalMinutesElapsed = int(totalSecondsElapsed / 60)
            print("total time elapsed: ", totalMinutesElapsed, " minutes ", totalSecondsElapsed - (totalMinutesElapsed * 60), " seconds")
            #time since last checkpoint:
            checkpointTime = time.time() - lastCheckpointTime
            checkPointMinutes = int(checkpointTime / 60)
            checkPointSeconds = checkpointTime - (checkPointMinutes * 60)
            print("time since last checkpoint: ", checkPointMinutes, " minutes ", checkPointSeconds, " seconds")
            lastCheckpointTime = time.time()
            print("Step: ", step, " train_loss: ", train_loss, " val_loss: ", val_loss, " optimizer: ", optimizer.param_groups[0]["lr"],"\n===============================")
            if val_loss < best_val:
                best_val = val_loss
                torch.save({
                    "model": model.state_dict(),"step": step,
                    "val_loss": val_loss, "config": {
                        "vocab_size": V,"seq_len": SEQUENCE_LENGTH,"rating_mean": bundle["rating_mean"],"rating_std": bundle["rating_std"],
                        "embed_dim": 64,"rating_dim": 16,"hidden_size": 512,"num_layers": 2,"dropout": DROPOUT,
                    },
                }, CKPT_DIR / "best.pt")


    print("done")
    torch.cuda.synchronize()"""