# Task-01: Text Generation with GPT-2

## What it does
Uses HuggingFace's `transformers` library to generate coherent text from a
prompt using GPT-2 (a transformer model by OpenAI). Includes both:
- `generate.py` — generate text using the base pretrained GPT-2 (works immediately)
- `fine_tune.py` — fine-tune GPT-2 on your own custom dataset for a personalized style

## How to run

### 1. Just generate text with base GPT-2 (fastest, do this first)
```bash
cd Task-01-Text-Generation-GPT2
python generate.py
```
First run will download the GPT-2 model (~500MB) — this only happens once.

### 2. Fine-tune on your own data (optional, for a stronger submission)
1. Replace the contents of `custom_dataset.txt` with your own text (see file for ideas).
2. Run:
   ```bash
   python fine_tune.py
   ```
   This can take a while on CPU (10-30+ min depending on dataset size/epochs).
   Reduce `num_train_epochs` in `fine_tune.py` if it's too slow.
3. Open `generate.py`, change the last call to pass `model_dir="./fine_tuned_model"`,
   then run `python generate.py` again to see your fine-tuned model in action.

## What to write in your submission
Compare generated text from the base model vs. your fine-tuned model on the
same prompt — that contrast is the actual point of the task.
