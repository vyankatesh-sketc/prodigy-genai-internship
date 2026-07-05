"""
Task-01: Text Generation with GPT-2
------------------------------------
Loads a pretrained GPT-2 model from HuggingFace and generates text
from a given prompt. This is the "inference" side of the task —
see fine_tune.py in this folder for how to fine-tune GPT-2 on your
own custom dataset.
"""

from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch


def generate_text(prompt: str, max_length: int = 100, num_return_sequences: int = 1,
                   model_dir: str = "gpt2"):
    """
    model_dir: "gpt2" downloads the base pretrained model.
               Pass "./fine_tuned_model" to use your fine-tuned checkpoint instead.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = GPT2Tokenizer.from_pretrained(model_dir)
    model = GPT2LMHeadModel.from_pretrained(model_dir).to(device)
    model.eval()

    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=max_length,
            num_return_sequences=num_return_sequences,
            no_repeat_ngram_size=2,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    results = [tokenizer.decode(o, skip_special_tokens=True) for o in output]
    return results


if __name__ == "__main__":
    prompt = "The future of artificial intelligence is"
    print(f"Prompt: {prompt}\n")

    outputs = generate_text(prompt, max_length=80, num_return_sequences=1)
    for i, text in enumerate(outputs, 1):
        print(f"--- Generated #{i} ---")
        print(text)
        print()
