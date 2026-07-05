# Task-03: Text Generation with Markov Chains

## What it does
Builds a statistical model that learns, from a body of text, the probability
of a word following a given sequence of previous words (the "order" of the
chain), then uses random sampling from those probabilities to generate new
text.

## How to run
```bash
cd Task-03-Markov-Chain
python markov_text_gen.py
```
No installs needed beyond base Python — this is a great first test that your
VS Code + Python setup works.

## Try it yourself
- Replace the contents of `sample_input.txt` with any text you like (a book,
  song lyrics, your own writing) — the more text, the better the output.
- Change `order=2` to `order=3` in the script for more coherent (but less
  random) sentences.
- Change `length=60` to generate longer/shorter output.

## What to write in your submission
Explain: what a Markov chain is, how "order" affects output quality, and
show a before/after example of order=1 vs order=2 generated text (the script
already prints both).
