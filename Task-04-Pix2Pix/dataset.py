"""
Dataset loader for pix2pix-style paired datasets (e.g. the facades dataset),
where each image file is actually TWO images side-by-side: input | target.
"""

import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class PairedImageDataset(Dataset):
    def __init__(self, root_dir, image_size=256):
        self.root_dir = root_dir
        self.files = sorted(os.listdir(root_dir))
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.files[idx])
        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        half = w // 2
        # Convention (facades dataset): left half = target (real photo),
        # right half = input (label/sketch). Adjust if your dataset differs.
        target = image.crop((0, 0, half, h))
        input_img = image.crop((half, 0, w, h))

        return self.transform(input_img), self.transform(target)
