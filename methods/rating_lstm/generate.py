"""
Author: technoteapot
Date: 12/8/2026
"""
import torch
from model import RatingLSTM
from prep import load_processed, UNK_ID, EOS_ID
from pathlib import Path

CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"

#function with simpler inputs to just generate text based on the rating and prompt
def make_script(rating, prompt, length, temperature,fileName="best.pt"):
    if isinstance(fileName, str):
        fileName = [fileName]
    for file in fileName:
        model, cfg, char_to_id,id_to_char = load_model(file)
        #ratings could be a list of ratings
        if isinstance(rating, (int, float)):
            rating = [rating]
        if isinstance(temperature, (int,float)):
            temperature = [temperature]
     #the text that has been generated:
        #this is if I want to pass in multiple different ratings or
        for t in temperature:
            for r in rating:
                print("===================TRAINING SET: " + file + "===============")
                print("================Rating: " + str(r) + " ========temperature: " + str(t) + "================")
                print(sample(model, cfg, char_to_id, id_to_char, r, prompt, length, t, "cuda"))


#device is the hardware to run the model on (going to be cuda)
def load_model(device="cuda", fileName="best.pt"):
    ckpt = torch.load(CKPT_DIR / "fileName", map_location=device)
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
    r = torch.tensor([(rating - cfg["rating_mean"]) / cfg["rating_std"]], dtype=torch.float32, device=device)
    #encode the prompt:
    ids = [char_to_id.get(c, UNK_ID) for c in prompt]
    x = torch.tensor([ids], dtype=torch.long, device=device)

    logits, hidden = model(x, r)
    logits = logits[:,-1,:]

    #now time to really generate some text
    generated = []
    for _ in range(length):
        probs = torch.softmax(logits / temperature, dim=1)
        next_id = torch.multinomial(probs, 1)
        token = next_id.item()
        if token == EOS_ID:
            break
        if token != UNK_ID:
            #if the generated token is NOT unknown or end then we can add it to the end of the generated
            generated.append(token)
        logits, hidden = model(next_id, r, hidden)
        logits = logits[:,-1,:]
    #return everything generated converted to text using the char_to_id dictionary
    return prompt + "".join(id_to_char[i] for i in generated)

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