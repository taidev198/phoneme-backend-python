import torch
from torch.utils.data import DataLoader
from .model import PhonemeCNN
from .dataset import PhonemeFrameDataset
import torch.optim as optim
import torch.nn.functional as F

def train_example(rows, label_map, epochs=3, lr=1e-3, batch_size=8, device='cpu'):
    ds = PhonemeFrameDataset(rows, label_map=label_map)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    model = PhonemeCNN(in_channels=1, n_classes=len(label_map)).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        n = 0
        for X, y in dl:
            X = X.to(device)
            y = y.to(device)
            preds = model(X)
            loss = F.cross_entropy(preds, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            n += 1
        print(f"Epoch {ep+1}/{epochs} avg loss {tot/max(1,n):.4f}")
    return model

