"""
STEP 5A - The language model wrapper.
Every LLM in this project is used through ONE method: generate(system, user) -> text.
To switch to a cloud model later, we write another class with the same method.
"""
from __future__ import annotations

import ollama

DEFAULT_MODEL = "llama3.2:3b"


class OllamaLLM:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.0):
        self.model = model
        # temperature 0 = always pick the most likely next word.
        # Higher = more creative and random. For factual HR answers we want 0.
        self.temperature = temperature

    def generate(self, system: str, user: str) -> str:
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": system},  # the rules the model must follow
                {"role": "user", "content": user},      # the actual request
            ],
            options={"temperature": self.temperature},
        )
        return response["message"]["content"].strip()


# Run this file directly to see an LLM answer WITHOUT your documents:

#   python -m app.llm
if __name__ == "__main__":
    llm = OllamaLLM()
    question = "How many days of paid sick leave do employees at our company get per year?"
    print(f"Question: {question}\n")
    print("Answer WITHOUT documents (no RAG):")
    print(llm.generate("You are a helpful HR assistant.", question))