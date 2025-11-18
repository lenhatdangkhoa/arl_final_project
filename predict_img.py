from diffusers import AutoencoderKL
import torch
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load your preprocessed tensors
train_imgs = torch.load("data/train_imgs.pt")   # [N, 3, H, W] in [0,1]
test_imgs  = torch.load("data/test_imgs.pt")

# Optional: resize to 512x512 for SD VAE (if not already)
def to_512(imgs):
    return F.interpolate(imgs, size=(512, 512), mode="bilinear", align_corners=False)

train_imgs_512 = to_512(train_imgs)
test_imgs_512  = to_512(test_imgs)

# VAE from Stable Diffusion (any SD1.x with VAE works)
vae = AutoencoderKL.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    subfolder="vae"
).to(device)
vae.eval()

# SD VAE expects [-1, 1]
train_imgs_sd = (train_imgs_512 * 2) - 1
test_imgs_sd  = (test_imgs_512 * 2) - 1

with torch.no_grad():
    train_latents = []
    for i in range(0, len(train_imgs_sd), 32):
        batch = train_imgs_sd[i:i+32].to(device)
        latents = vae.encode(batch).latent_dist.mean * 0.18215
        train_latents.append(latents.cpu())
    train_latents = torch.cat(train_latents, dim=0)  # [N, 4, 64, 64]

    test_latents = []
    for i in range(0, len(test_imgs_sd), 32):
        batch = test_imgs_sd[i:i+32].to(device)
        latents = vae.encode(batch).latent_dist.mean * 0.18215
        test_latents.append(latents.cpu())
    test_latents = torch.cat(test_latents, dim=0)

torch.save(train_latents, "processed/train_latents.pt")
torch.save(test_latents,  "processed/test_latents.pt")
