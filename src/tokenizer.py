
from pathlib import Path


class CharTokenizer:
    def __init__(self, text):
        # Create a sorted list of unique characters
        self.chars = sorted(set(text))

        # Vocabulary size
        self.vocab_size = len(self.chars)

        # Character -> integer ID
        self.stoi = {
            char: index
            for index, char in enumerate(self.chars)
        }

        # Integer ID -> character
        self.itos = {
            index: char
            for index, char in enumerate(self.chars)
        }

    def encode(self, text):
        """Convert text into a list of token IDs."""
        return [self.stoi[char] for char in text]

    def decode(self, token_ids):
        """Convert token IDs back into text."""
        return "".join(self.itos[index] for index in token_ids)


if __name__ == "__main__":
    # Load dataset
    data_path = Path("data/input.txt")
    text = data_path.read_text(encoding="utf-8")

    print("Dataset loaded successfully.")
    print(f"Total characters: {len(text)}")

    # Create tokenizer
    tokenizer = CharTokenizer(text)

    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Test encoding
    sample = "First Citizen:"
    encoded = tokenizer.encode(sample)

    # Test decoding
    decoded = tokenizer.decode(encoded)

    print("\nOriginal text:")
    print(sample)

    print("\nEncoded text:")
    print(encoded)

    print("\nDecoded text:")
    print(decoded)

    # Round-trip verification
    assert decoded == sample

    print("\nTokenizer verification successful!")
