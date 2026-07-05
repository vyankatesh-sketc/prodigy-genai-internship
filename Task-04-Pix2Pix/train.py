"""
Task-04: Image-to-Image Translation with cGAN (pix2pix)
-----------------------------------------------------------
Trains a conditional GAN (U-Net generator + PatchGAN discriminator) to
translate images from one domain to another (e.g. building facade labels
-> real facade photos), following Isola et al.'s pix2pix paper.

Before running: download a paired dataset (see README.md for the command)
and point --data_dir at the extracted train/ folder.
"""

import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from models import UNetGenerator, PatchDiscriminator
from dataset import PairedImageDataset


def train(data_dir, epochs=50, batch_size=4, lr=2e-4, image_size=256,
          sample_dir="samples", checkpoint_dir="checkpoints"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(sample_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    dataset = PairedImageDataset(data_dir, image_size=image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    gen = UNetGenerator().to(device)
    disc = PatchDiscriminator().to(device)

    opt_gen = torch.optim.Adam(gen.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_disc = torch.optim.Adam(disc.parameters(), lr=lr, betas=(0.5, 0.999))

    bce = nn.BCEWithLogitsLoss()
    l1 = nn.L1Loss()
    L1_LAMBDA = 100  # weight of L1 reconstruction loss vs. adversarial loss

    print(f"Training on {device} | {len(dataset)} image pairs | {epochs} epochs")

    for epoch in range(1, epochs + 1):
        for i, (input_img, target_img) in enumerate(loader):
            input_img, target_img = input_img.to(device), target_img.to(device)

            # --- Train Discriminator ---
            fake = gen(input_img)
            d_real = disc(input_img, target_img)
            d_fake = disc(input_img, fake.detach())
            d_loss = (bce(d_real, torch.ones_like(d_real)) +
                      bce(d_fake, torch.zeros_like(d_fake))) / 2

            opt_disc.zero_grad()
            d_loss.backward()
            opt_disc.step()

            # --- Train Generator ---
            d_fake_for_gen = disc(input_img, fake)
            g_adv_loss = bce(d_fake_for_gen, torch.ones_like(d_fake_for_gen))
            g_l1_loss = l1(fake, target_img) * L1_LAMBDA
            g_loss = g_adv_loss + g_l1_loss

            opt_gen.zero_grad()
            g_loss.backward()
            opt_gen.step()

            if i % 50 == 0:
                print(f"Epoch [{epoch}/{epochs}] Batch [{i}/{len(loader)}] "
                      f"D_loss: {d_loss.item():.4f} G_loss: {g_loss.item():.4f}")

        # Save a sample translation + checkpoint each epoch
        save_image(fake * 0.5 + 0.5, f"{sample_dir}/epoch_{epoch}.png")
        torch.save(gen.state_dict(), f"{checkpoint_dir}/gen_epoch_{epoch}.pth")

    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                         help="Path to folder of paired training images (e.g. facades/train)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    train(args.data_dir, epochs=args.epochs, batch_size=args.batch_size)
