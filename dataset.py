import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

def default_transforms(image_size=224, train=True):
    if train:
        return A.Compose([
            A.RandomResizedCrop(image_size, image_size, scale=(0.7,1.0)),
            A.HorizontalFlip(),
            A.RandomBrightnessContrast(),
            A.Normalize(),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(),
            ToTensorV2(),
        ])

class UTKFaceDataset(Dataset):
    """UTKFace expects filenames like: age_gender_ethnicity_date.jpg"""
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.files = [f for f in os.listdir(root_dir) if f.lower().endswith(('.jpg','.png'))]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def extract_age(self, filename):
        try:
            age = int(filename.split('_')[0])
            return age
        except:
            return -1

    def __getitem__(self, idx):
        fn = self.files[idx]
        age = self.extract_age(fn)
        path = os.path.join(self.root_dir, fn)
        img = np.array(Image.open(path).convert('RGB'))
        if self.transform:
            img = self.transform(image=img)['image']
        return img, torch.tensor(age, dtype=torch.float32)
