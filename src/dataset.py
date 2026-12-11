
import torch

from pathlib import Path
from tokenizer import CharTokenizer

# ----------------------------------
# 1. Load Dataset
# ----------------------------------

# Get the project root directory
project_root = Path(__file__).resolve().parent.parent

# Define the dataset file path
dataset_path = project_root / "data" / "input.txt"

# Load the dataset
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

print("\nDataset encoding completed!")
print("Total token IDs:", len(encoded_text))

print("\nFirst 50 token IDs:")
print(encoded_text[:50])


# ----------------------------------
# 4. Verify Encoding
# ----------------------------------

decoded_text = tokenizer.decode(encoded_text)

assert decoded_text == text

print("\nEncoding and decoding verification successful!")


# ----------------------------------
# 5. Split Dataset (80:20)
# ----------------------------------

split_index = int(0.8 * len(encoded_text))

train_data = encoded_text[:split_index]
val_data = encoded_text[split_index:]

print("\nDataset split completed!")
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

    # Select training or validation data
    data = train_data if split == "train" else val_data

    # Randomly generate starting positions
    ix = torch.randint(
        len(data) - block_size,
        (batch_size,)
    )

    # Create input sequences
    x = torch.stack([
        torch.tensor(data[i:i + block_size])
        for i in ix
    ])

    # Create target sequences shifted by one
    y = torch.stack([
        torch.tensor(data[i + 1:i + block_size + 1])
        for i in ix
    ])

    return x, y


# ----------------------------------
# 8. Test Batch Generation
# ----------------------------------

x, y = get_batch("train")

print("\nInput batch shape:")
print(x.shape)

print("\nTarget batch shape:")
print(y.shape)

print("\nInput batch:")
print(x)

print("\nTarget batch:")
print(y)


# ----------------------------------
# 9. Verify Batch Dimensions
# ----------------------------------

assert x.shape == (batch_size, block_size)
assert y.shape == (batch_size, block_size)

print("\nBatch verification successful!")
