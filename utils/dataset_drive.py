import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset
import os
import cv2
class DriveDataset(Dataset):
    def __init__(self,data_root,mode="training",transform=None):
        self.img_dir = os.path.join(data_root, mode, "images")
        self.mask_dir = os.path.join(data_root, mode, "1st_manual")
        # self.img_ids =oslistdir(self.img_dir)
        self.img_ids = os.listdir(self.img_dir)
        self.img_paths = [os.path.join(self.img_dir,img_id) for img_id in self.img_ids]
        self.transform = transform
        
    def __getitem__(self, index):
        img = cv2.imread(self.img_paths[index])
        seq_id = os.path.basename(self.img_paths[index]).split("_")[0]
        mask_path =os.path.join(self.mask_dir,seq_id+"_manual1.gif")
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

if __name__ == "__main__":
    data_root = r"D:\github\DSNet-main\data\DRIVE"
    train_dataset = DriveDataset(data_root)
    # img, mask = train_dataset[0]
    # print(img.shape, mask.shape)
    print(f"✓ 训练集加载成功: {len(train_dataset)} 个样本")
    # from PIL import Image
    # import numpy as np

    # data = np.array(Image.open(r"D:\github\DSNet-main\data\DRIVE\training\images\21_training.tif"))
    # print(data.shape)