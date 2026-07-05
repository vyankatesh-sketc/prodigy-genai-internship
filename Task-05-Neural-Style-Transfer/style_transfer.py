"""
Task-05: Neural Style Transfer
--------------------------------
Applies the artistic style of one image (style_image) onto the content
of another (content_image) using a pretrained VGG19 network, following
the classic Gatys et al. approach.

Put your two images in the images/ folder:
  images/content.jpg   <- the photo whose content you want to keep
  images/style.jpg     <- the painting/artwork whose style you want to copy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMSIZE = 256 if device.type == "cpu" else 512  # smaller on CPU for speed


def load_image(path, size=IMSIZE):
    image = Image.open(path).convert("RGB")
    loader = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ])
    image = loader(image).unsqueeze(0)
    return image.to(device, torch.float)


def im_convert(tensor):
    image = tensor.to("cpu").clone().detach().squeeze(0)
    image = transforms.ToPILImage()(image.clamp(0, 1))
    return image


class VGGFeatures(nn.Module):
    """Extracts specific layer activations from pretrained VGG19."""
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        self.vgg = vgg.to(device).eval()
        for p in self.vgg.parameters():
            p.requires_grad_(False)

        # Layer indices for content/style representations (standard Gatys et al. choices)
        self.content_layers = {"21": "conv4_2"}
        self.style_layers = {
            "0": "conv1_1", "5": "conv2_1", "10": "conv3_1",
            "19": "conv4_1", "28": "conv5_1",
        }

    def forward(self, x):
        content_feats, style_feats = {}, {}
        for name, layer in self.vgg._modules.items():
            x = layer(x)
            if name in self.content_layers:
                content_feats[self.content_layers[name]] = x
            if name in self.style_layers:
                style_feats[self.style_layers[name]] = x
        return content_feats, style_feats


def gram_matrix(tensor):
    _, c, h, w = tensor.size()
    tensor = tensor.view(c, h * w)
    return torch.mm(tensor, tensor.t())


def run_style_transfer(content_path, style_path, steps=200,
                        style_weight=1e6, content_weight=1, out_path="output.png"):
    content = load_image(content_path)
    style = load_image(style_path, size=content.shape[-1])  # match sizes
    target = content.clone().requires_grad_(True).to(device)

    model = VGGFeatures()

    content_target, _ = model(content)
    _, style_feats = model(style)
    style_grams = {layer: gram_matrix(f) for layer, f in style_feats.items()}

    style_weights = {
        "conv1_1": 1.0, "conv2_1": 0.75, "conv3_1": 0.5,
        "conv4_1": 0.25, "conv5_1": 0.25,
    }

    optimizer = optim.Adam([target], lr=0.02)

    print(f"Running style transfer for {steps} steps on {device}...")
    for step in range(1, steps + 1):
        target_content, target_style = model(target)

        c_loss = torch.mean((target_content["conv4_2"] - content_target["conv4_2"]) ** 2)

        s_loss = 0
        for layer, weight in style_weights.items():
            target_gram = gram_matrix(target_style[layer])
            style_gram = style_grams[layer]
            layer_loss = weight * torch.mean((target_gram - style_gram) ** 2)
            s_loss += layer_loss / (target_style[layer].shape[1] ** 2)

        total_loss = content_weight * c_loss + style_weight * s_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == steps:
            print(f"Step {step}/{steps} | total loss: {total_loss.item():.2f}")

    result = im_convert(target)
    result.save(out_path)
    print(f"Saved styled image to {out_path}")


if __name__ == "__main__":
    run_style_transfer(
        content_path="images/content.jpg",
        style_path="images/style.jpg",
        steps=200,
        out_path="images/output.png",
    )
