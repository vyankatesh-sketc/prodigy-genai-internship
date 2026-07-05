# Task-04: Image-to-Image Translation with cGAN (pix2pix)

## What it does
Implements pix2pix — a conditional GAN with a U-Net generator and a
PatchGAN discriminator — that learns to translate images from one domain
to another (e.g. building-facade label maps → realistic photos).

Files:
- `models.py` — the U-Net Generator and PatchGAN Discriminator
- `dataset.py` — loads paired images (input | target side-by-side in one file)
- `train.py` — the training loop

## Step 1 — Download a paired dataset
The classic dataset for this task is **facades** (400 training image pairs).
From this folder, run:

```bash
curl -O http://efrosgans.eecs.berkeley.edu/pix2pix/datasets/facades.tar.gz
tar -xzf facades.tar.gz
```

This creates a `facades/` folder with `train/`, `val/`, `test/` subfolders,
each image being an input+target pair side by side.

(If that server is slow/unavailable, other pix2pix-compatible datasets —
`maps`, `edges2shoes`, `cityscapes` — are hosted at the same base URL,
just swap the filename.)

## Step 2 — Train
```bash
python train.py --data_dir facades/train --epochs 50 --batch_size 4
```
- **This is the heaviest task in the set.** On CPU, expect each epoch to take
  several minutes to over an hour depending on your machine — 50 epochs on
  CPU could realistically take many hours. If you don't have a GPU:
  - Lower `--epochs` to something like 5-10 just to demonstrate it works
    and show sample outputs improving over epochs (that's enough to
    demonstrate the concept for a submission).
  - Lower `--batch_size` to 1 or 2 if you run out of memory.
- Sample generated images save to `samples/epoch_N.png` after every epoch,
  so you can watch progress without waiting for full training to finish.
- Model checkpoints save to `checkpoints/gen_epoch_N.pth`.

## Step 3 — Use a trained generator to translate a new image
Add a small inference script if needed, or load in Python:
```python
import torch
from models import UNetGenerator
from PIL import Image
from torchvision import transforms

gen = UNetGenerator()
gen.load_state_dict(torch.load("checkpoints/gen_epoch_50.pth", map_location="cpu"))
gen.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3),
])
img = transform(Image.open("your_input.jpg").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    output = gen(img)
```

## What to write in your submission
Show `samples/epoch_1.png` vs a later epoch side by side to demonstrate the
generator improving over training, and briefly explain the roles of the
generator (produce realistic translations) vs. discriminator (distinguish
real pairs from generated ones) and why L1 loss is added on top of the
adversarial loss.
