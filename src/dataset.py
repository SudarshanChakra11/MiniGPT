
import torch
from pathlib import Path
from tokenizer import CharTokenizer


# ----------------------------------
# 1. Load Dataset
# ----------------------------------

project_root = Path(__file__).resolve().parent.parent
dataset_path = project_root / "data" / "input.txt"

with open(dataset_path, "r", encoding="utf-8") as file:
    text = file.read()

print("Dataset loaded successfully!")
print("Total characters:", len(text))


# ----------------------------------
# 2. Create Tokenizer
# ----------------------------------

tokenizer = CharTokenizer(text)

print("Vocabulary size:", tokenizer.vocab_size)


# ----------------------------------
# 3. Encode Dataset
# ----------------------------------

encoded_text = tokenizer.encode(text)

print("Total token IDs:", len(encoded_text))


# ----------------------------------
# 4. Verify Encoding
# ----------------------------------

decoded_text = tokenizer.decode(encoded_text)

assert decoded_text == text

print("Encoding and decoding verification successful!")


# ----------------------------------
# 5. Split Dataset (80:20)
# ----------------------------------

split_index = int(0.8 * len(encoded_text))

train_data = encoded_text[:split_index]
val_data = encoded_text[split_index:]

print("Training tokens:", len(train_data))
print("Validation tokens:", len(val_data))


# ----------------------------------
# 6. Batch Configuration
# ----------------------------------

batch_size = 4
block_size = 8


# ----------------------------------
# 7. Generate Batches
# ----------------------------------

def get_batch(split):

    if split not in ("train", "val"):
        raise ValueError("split must be 'train' or 'val'")

    data = train_data if split == "train" else val_data

    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        torch.tensor(
            data[i:i + block_size],
            dtype=torch.long
        )
        for i in ix
    ])

    y = torch.stack([
        torch.tensor(
            data[i + 1:i + block_size + 1],
            dtype=torch.long
        )
        for i in ix
    ])

    return x, y


# ----------------------------------
# 8. Test Batch Generation
# ----------------------------------

if __name__ == "__main__":

    x, y = get_batch("train")

    print("\nInput batch shape:", x.shape)
    print("Target batch shape:", y.shape)

    print("\nInput batch:")
    print(x)

    print("\nTarget batch:")
    print(y)

    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)

    print("\nBatch verification successful!")
