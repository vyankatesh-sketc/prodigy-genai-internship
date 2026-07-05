"""
Task-03: Text Generation with Markov Chains
--------------------------------------------
Builds a statistical model that predicts the next word based on the
previous N words (the 'order' of the chain), then uses it to generate
new text. No external ML libraries needed - pure Python + random.
"""

import random
import re
from collections import defaultdict


class MarkovChainTextGenerator:
    def __init__(self, order: int = 2):
        """
        order: how many previous words are used as context to predict the
        next word. order=1 -> uses 1 word of history, order=2 -> uses 2, etc.
        Higher order = more coherent but less creative/random.
        """
        self.order = order
        self.model = defaultdict(list)
        self.starts = []  # possible starting n-grams for generation

    def _tokenize(self, text: str):
        # Keep basic punctuation as separate tokens so generated text reads naturally
        text = re.sub(r"\s+", " ", text)
        tokens = re.findall(r"[A-Za-z']+|[.,!?;]", text)
        return tokens

    def train(self, text: str):
        tokens = self._tokenize(text)
        if len(tokens) <= self.order:
            raise ValueError("Training text is too short for the chosen order.")

        for i in range(len(tokens) - self.order):
            key = tuple(tokens[i:i + self.order])
            next_word = tokens[i + self.order]
            self.model[key].append(next_word)
            if i == 0 or tokens[i - 1] in (".", "!", "?"):
                self.starts.append(key)

        if not self.starts:
            self.starts = list(self.model.keys())

    def generate(self, length: int = 50) -> str:
        if not self.model:
            raise RuntimeError("Call train() before generate().")

        current = random.choice(self.starts)
        result = list(current)

        for _ in range(length):
            choices = self.model.get(current)
            if not choices:
                current = random.choice(list(self.model.keys()))
                choices = self.model[current]
            next_word = random.choice(choices)
            result.append(next_word)
            current = tuple(result[-self.order:])

        # Join tokens back into readable text
        text = ""
        for tok in result:
            if tok in ".,!?;":
                text = text.rstrip() + tok + " "
            else:
                text += tok + " "
        return text.strip().capitalize()


if __name__ == "__main__":
    with open("sample_input.txt", "r", encoding="utf-8") as f:
        corpus = f.read()

    print("Training Markov chain (order=2) on sample_input.txt ...\n")
    gen = MarkovChainTextGenerator(order=2)
    gen.train(corpus)

    print("=== Generated text (order=2) ===")
    print(gen.generate(length=60))

    print("\n=== Generated text (order=1, more random) ===")
    gen1 = MarkovChainTextGenerator(order=1)
    gen1.train(corpus)
    print(gen1.generate(length=60))
