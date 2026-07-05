# Task-02: Image Generation with Pre-trained Models

## What it does
Generates images from a text prompt using **Stable Diffusion**, a
pretrained generative model (this is the modern, actively-maintained
equivalent of DALL-E-mini, which is largely deprecated/hard to run today —
using Stable Diffusion is the standard choice and satisfies the task).

## How to run
```bash
cd Task-02-Image-Generation
python generate.py
```
- First run downloads the model (~4GB) — only happens once, needs a decent
  internet connection.
- The generated image saves as `generated_city.png` in this folder.
- Change the `prompt` variable at the bottom of `generate.py` to generate
  whatever you like.

## Performance notes
- **With an NVIDIA GPU + CUDA:** takes ~5-15 seconds per image.
- **On CPU only:** can take 3-10+ minutes per image. This is expected —
  diffusion models are computationally heavy. To speed up testing:
  - Lower `steps=25` to `steps=15` in the script (slightly lower quality,
    much faster)
  - Generate one image at a time while you work on other tasks

## Lighter alternative (if your machine really struggles)
If Stable Diffusion is too heavy for your laptop, you can swap the model
for a smaller one in `load_pipeline()`, e.g.:
```python
pipe = load_pipeline(model_id="segmind/small-sd")
```
Smaller/distilled models trade some quality for speed.

## What to write in your submission
Show 2-3 generated images with their prompts, and mention what model you
used and why (Stable Diffusion vs. the originally-suggested DALL-E-mini).
