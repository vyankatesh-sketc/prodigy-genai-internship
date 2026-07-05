"""
Pix2Pix model definitions: a U-Net Generator and a PatchGAN Discriminator.
Based on the original pix2pix paper (Isola et al., 2017).
"""

import torch
import torch.nn as nn


def down_block(in_c, out_c, batchnorm=True):
    layers = [nn.Conv2d(in_c, out_c, 4, stride=2, padding=1, bias=not batchnorm)]
    if batchnorm:
        layers.append(nn.BatchNorm2d(out_c))
    layers.append(nn.LeakyReLU(0.2))
    return nn.Sequential(*layers)


def up_block(in_c, out_c, dropout=False):
    layers = [
        nn.ConvTranspose2d(in_c, out_c, 4, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
    ]
    if dropout:
        layers.append(nn.Dropout(0.5))
    layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class UNetGenerator(nn.Module):
    """U-Net with skip connections: image -> image translation."""
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.d1 = down_block(in_channels, 64, batchnorm=False)
        self.d2 = down_block(64, 128)
        self.d3 = down_block(128, 256)
        self.d4 = down_block(256, 512)
        self.d5 = down_block(512, 512)
        self.d6 = down_block(512, 512)
        self.d7 = down_block(512, 512, batchnorm=False)  # bottleneck

        self.u1 = up_block(512, 512, dropout=True)
        self.u2 = up_block(1024, 512, dropout=True)
        self.u3 = up_block(1024, 512, dropout=True)
        self.u4 = up_block(1024, 256)
        self.u5 = up_block(512, 128)
        self.u6 = up_block(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        d6 = self.d6(d5)
        d7 = self.d7(d6)

        u1 = self.u1(d7)
        u2 = self.u2(torch.cat([u1, d6], 1))
        u3 = self.u3(torch.cat([u2, d5], 1))
        u4 = self.u4(torch.cat([u3, d4], 1))
        u5 = self.u5(torch.cat([u4, d3], 1))
        u6 = self.u6(torch.cat([u5, d2], 1))
        return self.final(torch.cat([u6, d1], 1))


class PatchDiscriminator(nn.Module):
    """PatchGAN: classifies overlapping patches of the image as real/fake,
    conditioned on the input image (concatenated channel-wise)."""
    def __init__(self, in_channels=3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(in_channels * 2, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            down_block(64, 128),
            down_block(128, 256),
            down_block(256, 512),
            nn.Conv2d(512, 1, 4, padding=1),
        )

    def forward(self, input_img, target_img):
        x = torch.cat([input_img, target_img], dim=1)
        return self.model(x)
