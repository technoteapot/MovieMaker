"""
Author: technoteapot
Date: 12/8/2026
"""
import torch
from model import RatingLSTM
from prep import load_processed, UNK_ID, EOS_ID
from pathlib import Path

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"

#device is the hardware to run the model on (going to be cuda)
def load_model(device):
    ckpt = torch.load(CKPT_DIR / "best.pt", map_location=device)
    cfg  = ckpt["config"]
    model = RatingLSTM(vocab_size=cfg["vocab_size"], embed_dim=cfg["embed_dim"],
    rating_dim=cfg["rating_dim"], hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"], dropout=cfg["dropout"])
    #laod the model
    model.load_state_dict(ckpt["model"])
    #put the model onto the gpu
    model.to(device)
    #eval on the model
    model.eval()
    bundle = load_processed()
    return model, cfg, bundle["char_to_id"], bundle["id_to_char"]

#turn of gradient because we're not training it is not necessary
@torch.no_grad()
def sample(model, cfg, char_to_id, id_to_char, rating, prompt, length, temperature, device):
    r = torch.tensor((rating - cfg["rating_mean"]) / cfg["rating_std"], dtype=torch.float32, device=device)
    #encode the prompt:
    ids = [char_to_id.get(c, UNK_ID) for c in prompt]
    x = torch.tensor([ids], dtype=torch.long, device=device)

    logits, hidden = model(x, r)
    logits = logits[:,-1,:]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg, char_to_id, id_to_char = load_model(device)
    print("loaded, vocab:", len(char_to_id))
    sample(model, cfg, char_to_id, id_to_char, 8.5, "JOHN: ", 600, 0.8, device)
    for rating in (4.0, 8.5):
        torch.manual_seed(0)
        text = sample(model, cfg, char_to_id, id_to_char, rating, "JOHN: ", 600, 0.8, device)
        print(f"===== rating {rating} =====")
        print(text)
        print()