from PIL import Image
import torch
import numpy as np
import torchvision
from torch.utils.data import Dataset, DataLoader
import tqdm
from transformers import AutoProcessor, GitForCausalLM
from modeling_git import GitForCausalLMClipEmb
import pickle

class NSDDataset(Dataset):

    def __init__(self, fmri_data, imgs_data, caption_data, transforms=None):
        self.fmri_data = np.load(fmri_data)
        self.imgs_data = np.load(imgs_data).astype(np.uint8)
        self.caption_data = np.load(caption_data, allow_pickle=True)
        self.transforms = transforms

    def __len__(self):
        return len(self.fmri_data)
    
    def __getitem__(self,idx):
        fmri=torch.tensor(self.fmri_data[idx])
        img=Image.fromarray(self.imgs_data[idx])
        
        if self.transforms:
            img=self.transforms(img)

        # Returning first non-empty caption
        first_non_empty = next(s for s in self.caption_data[idx] if s.strip())
        caption = first_non_empty
        
        return fmri,img,caption
    
FMRI_PATH = "/home/kle/brain-diffuser/data/processed_data/subj01"
fmri_train = f"{FMRI_PATH}/nsd_train_fmriavg_nsdgeneral_sub1.npy"
fmri_test = f"{FMRI_PATH}/nsd_test_fmriavg_nsdgeneral_sub1.npy"
imgs_train = f"{FMRI_PATH}/nsd_train_stim_sub1.npy"
imgs_test = f"{FMRI_PATH}/nsd_test_stim_sub1.npy"
captions_train = f"{FMRI_PATH}/nsd_train_cap_sub1.npy"
captions_test = f"{FMRI_PATH}/nsd_test_cap_sub1.npy"

tf = torchvision.transforms.ToTensor()
train_dataset = NSDDataset(fmri_train, imgs_train, captions_train, transforms=tf)
test_dataset = NSDDataset(fmri_test, imgs_test, captions_test, transforms=tf)
print(f"Train dataset size: {len(train_dataset)}")
print(f"Test dataset size: {len(test_dataset)}")


BS = 128
device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained("microsoft/git-base-coco")
model = GitForCausalLM.from_pretrained("microsoft/git-base-coco").to(device)
git_model = GitForCausalLMClipEmb.from_pretrained("microsoft/git-base-coco").to(device)
vision_encoder = git_model.git.image_encoder
train_dataloader=DataLoader(train_dataset,BS,shuffle=True)
test_dataloader=DataLoader(test_dataset,BS,shuffle=False)

train_fmri=[]
train_imgs=[]
train_captions=[]
train_clip_img_embeds=[]
for x,y,c in tqdm.tqdm(train_dataloader):
    train_fmri.append(x)
    train_imgs.append(y)
    train_captions+=list(c)

    #encode images in autoencoder and save z representation
    with torch.no_grad():            
        pixel_values= processor(images=y, return_tensors="pt").pixel_values.to(device)
        image_features=vision_encoder(pixel_values).last_hidden_state.cpu()
        train_clip_img_embeds.append(image_features)

train_clip_img_embeds = torch.cat(train_clip_img_embeds,axis=0)
train_fmri = torch.cat(train_fmri,axis=0)
train_imgs = torch.cat(train_imgs,axis=0)

test_fmri=[]
test_imgs=[]
test_captions=[]
test_clip_img_embeds=[]
for x,y,c in tqdm.tqdm(test_dataloader):
    test_fmri.append(x)
    test_imgs.append(y)
    test_captions+=list(c)

    #encode images in autoencoder and save z representation
    with torch.no_grad():            
        pixel_values= processor(images=y, return_tensors="pt").pixel_values.to(device)
        image_features=vision_encoder(pixel_values).last_hidden_state.cpu()
        test_clip_img_embeds.append(image_features)
test_clip_img_embeds = torch.cat(test_clip_img_embeds,axis=0)
test_fmri = torch.cat(test_fmri,axis=0)
test_imgs = torch.cat(test_imgs,axis=0)

torch.save(train_fmri,f"data/train_fmri.pt")
torch.save(train_clip_img_embeds,f"data/train_clip_img_embeds.pt")
torch.save(train_imgs,f"data/train_imgs.pt")
with open(f"data/train_captions.sav","wb") as f:
    pickle.dump(train_captions,f)

torch.save(test_fmri,f"data/test_fmri.pt")
torch.save(test_clip_img_embeds,f"data/test_clip_img_embeds.pt")
torch.save(test_imgs,f"data/test_imgs.pt")
with open(f"data/test_captions.sav","wb") as f:
    pickle.dump(test_captions,f)

print("Finished saving data")