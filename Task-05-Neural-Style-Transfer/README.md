# Task-05: Neural Style Transfer

## What it does
Blends the **content** of one image (e.g. your photo) with the **style**
of another (e.g. a famous painting like Van Gogh's Starry Night), using a
pretrained VGG19 network — the classic Gatys et al. neural style transfer
technique.

## How to run
1. Put two images in the `images/` folder:
   - `images/content.jpg` — the photo whose content you want to preserve
   - `images/style.jpg` — the artwork whose style you want to apply
   (any photo + any painting image works; search "van gogh starry night jpg"
   or use one of your own photos)
2. Run:
   ```bash
   cd Task-05-Neural-Style-Transfer
   python style_transfer.py
   ```
3. The result saves to `images/output.png`. Takes ~2-5 min on CPU, seconds
   on GPU.

## Tuning tips
- Increase `steps=200` for a more refined result (slower).
- Increase `style_weight` for a stronger style effect; increase
  `content_weight` to preserve more of the original photo's detail.

## What to write in your submission
Show the content image, style image, and output side by side, and briefly
explain how content loss vs. style loss (via Gram matrices) work together.
