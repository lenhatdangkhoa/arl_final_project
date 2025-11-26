from diffusers import AutoencoderKL
import torch
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32

# Load your preprocessed tensors
train_imgs = torch.load("data/train_imgs.pt")   # [N, 3, H, W] in [0,1]
test_imgs  = torch.load("data/test_imgs.pt")
print(train_imgs.shape) #8859 x 3 x 425 x 425

# # --- SDXL prefers 1024x1024 ---
# def to_1024(imgs):
#     return F.interpolate(imgs, size=(1024, 1024), mode="bilinear", align_corners=False)

# train_imgs_1024 = to_1024(train_imgs)
# test_imgs_1024  = to_1024(test_imgs)

def to_512(imgs):
    return F.interpolate(imgs, size=(512, 512), mode="bilinear", align_corners=False)

train_imgs_512 = to_512(train_imgs)
test_imgs_512  = to_512(test_imgs)
# VAE from Stable Diffusion (any SD1.x with VAE works)
vae = AutoencoderKL.from_pretrained(
    "stabilityai/stable-diffusion-2-1-base",
    subfolder="vae"
).to(device)
vae.eval()

# SD VAE expects [-1, 1]
train_imgs_sd = (train_imgs_512 * 2) - 1
test_imgs_sd  = (test_imgs_512 * 2) - 1
#SCALE = 0.13025
SCALE = 0.18215
with torch.no_grad():
    train_latents = []
    for i in range(0, len(train_imgs_sd), BATCH_SIZE):
        batch = train_imgs_sd[i:i+BATCH_SIZE].to(device)
        latents = vae.encode(batch).latent_dist.mean * SCALE
        train_latents.append(latents.cpu())
        print(f"Processed {i+len(batch)}/{len(train_imgs_sd)} training images")
    train_latents = torch.cat(train_latents, dim=0)  # [N, 4, 64, 64]

    test_latents = []
    for i in range(0, len(test_imgs_sd), BATCH_SIZE):
        batch = test_imgs_sd[i:i+BATCH_SIZE].to(device)
        latents = vae.encode(batch).latent_dist.mean * SCALE
        test_latents.append(latents.cpu())
        print(f"Processed {i+len(batch)}/{len(test_imgs_sd)} test images")
    test_latents = torch.cat(test_latents, dim=0)

torch.save(train_latents, "processed/train_latents.pt")
torch.save(test_latents,  "processed/test_latents.pt")
