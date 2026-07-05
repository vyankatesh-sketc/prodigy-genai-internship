"""
Task-02: Image Generation with Pre-trained Models
---------------------------------------------------
Uses HuggingFace's `diffusers` library to generate images from text
prompts using Stable Diffusion (a widely-used open pretrained
generative model, similar in spirit to DALL-E).

WARNING: this downloads a multi-GB model on first run and is heavy to run
on CPU (can take several minutes per image without a GPU). If it's too
slow, reduce num_inference_steps below, or read the "Lighter alternative"
note in README.md.
"""

import torch
from diffusers import StableDiffusionPipeline


def load_pipeline(model_id: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
    safety_checker=None,
    requires_safety_checker=False,
)
    pipe = pipe.to(device)
    print(f"Pipeline loaded on device: {device}")
    return pipe


def generate_image(pipe, prompt: str, steps: int = 25, out_path: str = "output.png"):
    image = pipe(prompt, num_inference_steps=steps).images[0]
    image.save(out_path)
    print(f"Saved: {out_path}")
    return image


if __name__ == "__main__":
    pipe = load_pipeline()

    prompt = "a futuristic city skyline at sunset, digital art, highly detailed"
    generate_image(pipe, prompt, steps=25, out_path="generated_city.png")
