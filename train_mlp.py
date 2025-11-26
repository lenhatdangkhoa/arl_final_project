from sklearn.linear_model import Ridge
import numpy as np
import pandas as pd
import torch
import pickle
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score

class MLP(nn.Module):
    def __init__(self, inp, out, hid=1024, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(inp),
            nn.Linear(inp, hid),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hid, out)
        )

    def forward(self, x):
        return self.net(x)
# Load data
train_fmri = torch.load("data/train_fmri.pt").float()
test_fmri  = torch.load("data/test_fmri.pt").float()
train_latents = torch.load("processed/train_latents.pt").float()   # [N, 4, 64, 64]
test_latents  = torch.load("processed/test_latents.pt").float()   

print(train_fmri.shape) #8859 x 37496
print(train_latents.shape) #8859 x 4 x 64 x 64
y_train = train_latents.reshape(train_latents.size(0), -1)  # [N, 16384]
y_test  = test_latents.reshape(test_latents.size(0), -1)
train_mean = torch.mean(train_fmri, axis=0)
train_std  = torch.std(train_fmri, axis=0)

train_fmri = (train_fmri - train_mean) / train_std
test_fmri  = (test_fmri  - train_mean) / train_std

# print("Training Ridge...")

# ridge = Ridge(
#     alpha=6e5,                 # regularization strength
#     fit_intercept=False,       # fMRI already normalized
#     solver="auto",             # automatically picks efficient solver
# )

# ridge.fit(train_fmri, y_train)

# print("Done.")

# # -------------------------------
# # Evaluate
# # -------------------------------

# pred_test = ridge.predict(test_fmri)  # numpy array

# # Flatten true latents and convert to numpy
# y_test_np = y_test.reshape(y_test.shape[0], -1)
# if isinstance(y_test_np, torch.Tensor):
#     y_test_np = y_test_np.numpy()

# # Normalize
# pred_norm = pred_test / np.linalg.norm(pred_test, axis=1, keepdims=True)
# true_norm = y_test_np / np.linalg.norm(y_test_np, axis=1, keepdims=True)

# # Cosine similarity
# cos = (pred_norm * true_norm).sum(axis=1).mean()


# # R2 score
# r2 = r2_score(y_test, pred_test, multioutput="variance_weighted")

# print(f"Test Cosine: {cos:.4f}")
# print(f"Test R2:     {r2:.4f}")
# import joblib
# joblib.dump({
#     "ridge": ridge,
#     "train_mean": train_mean,
#     "train_std": train_std
# }, "models/ridge_latent_decoder.pkl")

# print("Saved → models/ridge_latent_decoder.pkl")

train_loader = DataLoader(TensorDataset(train_fmri, y_train),
                          batch_size=128, shuffle=True)
test_loader  = DataLoader(TensorDataset(test_fmri,  y_test),
                          batch_size=128, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP(train_fmri.shape[1], y_train.shape[1],
            hid=1024, drop=0.1).to(device)

opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
for epoch in range(1, 20):
    model.train()
    running = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        pred = model(xb)
        loss = F.mse_loss(pred, yb)

        opt.zero_grad()
        loss.backward()
        opt.step()

        running += loss.item() * xb.size(0)

    # ----- Test -----
    model.eval()
    with torch.no_grad():
        P, T = [], []
        for xb, yb in test_loader:
            pred = model(xb.to(device)).cpu()
            P.append(pred)
            T.append(yb)

        P, T = torch.cat(P), torch.cat(T)

        # Use cosine similarity for comparison
        Pn = F.normalize(P, dim=-1)
        Tn = F.normalize(T, dim=-1)
        cos = F.cosine_similarity(Pn, Tn, dim=-1).mean().item()

        r2 = r2_score(T.numpy(), P.numpy(),
                      multioutput='variance_weighted')

    print(f"Epoch {epoch:02d} | "
          f"Train Loss: {running/len(train_loader.dataset):.4f} | "
          f"Test Cosine: {cos:.4f} | Test R2: {r2:.4f}")


# ------------------------------------------------
# Save Model + Normalization Stats
# ------------------------------------------------
torch.save({
    "model_state_dict": model.state_dict(),
    "train_mean": train_mean,
    "train_std": train_std
}, "models/fmri_to_latent_mlp.pth")

print("Saved → models/fmri_to_latent_mlp.pth")
# train_fmri = torch.load("data/train_fmri.pt").float()
# train_clip_img_embeds= torch.load("data/train_clip_img_embeds.pt").float()
# train_imgs=torch.load("data/train_imgs.pt")
# with open("data/train_captions.sav","rb") as f:
#     train_captions=pickle.load(f)

# test_fmri = torch.load("data/test_fmri.pt").float()
# test_clip_img_embeds= torch.load("data/test_clip_img_embeds.pt").float()
# test_imgs=torch.load("data/test_imgs.pt")
# with open("data/test_captions.sav","rb") as f:
#     test_captions=pickle.load(f)

# Normalizing fMRI data
# train_mean = torch.mean(train_fmri,axis=0)
# train_std = torch.std(train_fmri,axis=0)
# train_fmri = (train_fmri - train_mean) / train_std
# test_fmri = (test_fmri - train_mean) / train_std
# y_train = train_clip_img_embeds.reshape(train_clip_img_embeds.shape[0], -1)
# y_test = test_clip_img_embeds.reshape(test_clip_img_embeds.shape[0], -1)
# # Train model
# train_loader = DataLoader(TensorDataset(train_fmri, y_train), batch_size=128, shuffle=True)
# test_loader  = DataLoader(TensorDataset(test_fmri,  y_test),  batch_size=128, shuffle=False)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = MLP(train_fmri.shape[1], y_train.shape[1], hid=1024, drop=0.2).to(device)
# opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

# for epoch in range(1, 10):
#     # train
#     model.train()
#     running = 0.0
#     for xb, yb in train_loader:
#         xb, yb = xb.to(device), yb.to(device)
#         pred = model(xb)
#         loss = F.mse_loss(pred, yb)
#         opt.zero_grad(); loss.backward(); opt.step()
#         running += loss.item() * xb.size(0)
    
#     model.eval()
#     with torch.no_grad():
#         P, T = [], []
#         for xb, yb in test_loader:
#             pred = model(xb.to(device)).cpu()
#             P.append(pred); T.append(yb)
#         P, T = torch.cat(P), torch.cat(T)
#         Pn = F.normalize(P, dim=-1); Tn = F.normalize(T, dim=-1)
#         cos = F.cosine_similarity(Pn, Tn, dim=-1).mean().item()
#         r2  = r2_score(T.numpy(), P.numpy(), multioutput='variance_weighted')
#     print(f"Epoch {epoch:02d} | Train Loss: {running/len(train_loader.dataset):.4f} | Test Cosine: {cos:.4f} | Test R2: {r2:.4f}")

# # Save the model
# torch.save(model.state_dict(), "models/ridge_mlp.pth")