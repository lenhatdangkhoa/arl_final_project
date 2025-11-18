import torch 
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, inp, out, hid=1024, drop=0.2):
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
    
train_fmri = torch.load("data/train_fmri.pt").float()
test_fmri  = torch.load("data/test_fmri.pt").float()
train_latents = torch.load("processed/train_latents.pt").float()  # [N, 4, 64, 64]
test_latents  = torch.load("processed/test_latents.pt").float()

# Normalize fMRI as before
train_mean = train_fmri.mean(axis=0)
train_std  = train_fmri.std(axis=0)
train_fmri = (train_fmri - train_mean) / train_std
test_fmri  = (test_fmri  - train_mean) / train_std

# Flatten latents for regression
y_train = train_latents.view(train_latents.size(0), -1)  # [N, 4*64*64]
y_test  = test_latents.view(test_latents.size(0), -1)

train_loader = DataLoader(TensorDataset(train_fmri, y_train), batch_size=128, shuffle=True)
test_loader  = DataLoader(TensorDataset(test_fmri,  y_test),  batch_size=128, shuffle=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP(train_fmri.shape[1], y_train.shape[1], hid=1024, drop=0.2).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
