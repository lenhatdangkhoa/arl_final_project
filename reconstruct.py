from diffusers import AutoencoderKL
import torchvision.utils as vutils
import torch
import torch.nn as nn
import torch.nn.functional as F 
device = torch.device("cpu")

print(device)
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
    
# ----- Load model + stats -----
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

ckpt = torch.load("models/fmri_to_latent_mlp.pth", map_location=device)
model = MLP(train_fmri.shape[1], y_train.shape[1], hid=1024, drop=0.2).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

train_mean = ckpt["train_mean"].to(device)
train_std  = ckpt["train_std"].to(device)

# ----- Load raw test fMRI again and normalize -----
raw_test_fmri = torch.load("data/test_fmri.pt").float().to(device)
test_fmri_norm = (raw_test_fmri - train_mean) / train_std

# ----- Load VAE -----
vae = AutoencoderKL.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    subfolder="vae"
).to(device)
vae.eval()

with torch.no_grad():
    # Predict latents from fMRI
    pred_latents_flat = model(test_fmri_norm)           # [N, 4*64*64]
    pred_latents = pred_latents_flat.view(-1, 4, 64, 64)

    # Decode: note the / 0.18215 to invert the encode scaling
    decoded = vae.decode(pred_latents / 0.18215).sample  # [N, 3, 512, 512]

    # Convert from [-1,1] -> [0,1]
    pred_imgs = (decoded.clamp(-1, 1) + 1) / 2

test_imgs_raw = torch.load("data/test_imgs.pt").float()   # [N, 3, H, W] in [0,1]
gt_imgs_512 = F.interpolate(test_imgs_raw, size=(512, 512),
                            mode="bilinear", align_corners=False)


N_SHOW = 8  # how many pairs you want to visualize
gt_show = gt_imgs_512[:N_SHOW]
pred_show = pred_imgs[:N_SHOW]

# Stack: first all GT, then all predictions -> 2 rows of N_SHOW
grid_tensor = torch.cat([gt_show, pred_show], dim=0)  # [2*N_SHOW, 3, 512, 512]

vutils.save_image(grid_tensor, "gt_vs_pred.png", nrow=N_SHOW)
print("Saved GT vs predicted grid to gt_vs_pred.png")
