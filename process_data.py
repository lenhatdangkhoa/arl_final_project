from PIL import Image
import torch
import numpy as np
from torch.utils.data import Dataset

class NSDDataset(Dataset):
    
    def __init__(self, fmri_data,imgs_data,caption_data,transforms=None):
        self.fmri_data=np.load(fmri_data)
        self.imgs_data=np.load(imgs_data).astype(np.uint8)
        self.caption_data=np.load(caption_data,allow_pickle=True)
        self.transforms=transforms
        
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
    
