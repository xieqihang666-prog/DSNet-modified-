import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
import os
import cv2

class CrackDataset(Dataset):
    def __init__(self, data_root, mode="train", transform=None):
        self.img_dir = os.path.join(data_root, mode, "images")
        self.mask_dir = os.path.join(data_root, mode, "masks")
        self.img_ids = os.listdir(self.img_dir)
        self.img_paths = [os.path.join(self.img_dir, img_id) for img_id in self.img_ids]
        self.transform = transform
        
    def __getitem__(self, index):
        img = cv2.imread(self.img_paths[index])
        mask_path = os.path.join(self.mask_dir, os.path.basename(self.img_paths[index]))
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if self.transform is not None:
            augmented = self.transform(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']
        img_id = os.path.splitext(os.path.basename(self.img_paths[index]))[0]
        img = img.float()
        mask = mask.unsqueeze(2).float()/255.0

        return img, mask, {'img_id': img_id, 'img_path': self.img_paths[index], 'mask_path': mask_path}
    
    def __len__(self):
        return len(self.img_ids)