"""
Author: technoteapot
Date: 12/8/2026
"""
import torch
import torch.nn as nn


class RatingLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, rating_dim=16, hidden_size=512, num_layers=2, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.rating_proj = nn.Linear(1, rating_dim)
        self.lstm = nn.LSTM(input_size=embed_dim + rating_dim, hidden_size=hidden_size, num_layers=num_layers,
                            dropout=dropout,batch_first=True)
        self.out = nn.Linear(hidden_size, vocab_size)

    def forward(self, x, r, hidden=None):
        T = x.shape[1]
        emb = self.embed(x)
        rating_feat = self.rating_proj(r.unsqueeze(1))

        rating_feat = rating_feat.unsqueeze(1).expand(-1, T, -1)
        combined = torch.cat([emb, rating_feat], dim=2)
        out, hidden = self.lstm(combined, hidden)
        logits = self.out(out)
        return logits, hidden




if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    model = RatingLSTM(vocab_size=92).to(device)

    # fake batch: 4 windows of 10 characters, one rating each
    x = torch.randint(0, 92, (4, 10)).to(device)
    r = torch.randn(4).to(device)

    logits, hidden = model(x, r)
    print("logits:", logits.shape)           # expect (4, 10, 92)
    print("hidden:", hidden[0].shape)        # expect (2, 4, 512): layers, batch, hidden

    # initial loss on random targets: an untrained model should be near ln(92) = 4.52
    y = torch.randint(0, 92, (4, 10)).to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    loss = loss_fn(logits.reshape(-1, 92), y.reshape(-1))
    print("initial loss:", loss.item())

    print("parameters:", sum(p.numel() for p in model.parameters()))