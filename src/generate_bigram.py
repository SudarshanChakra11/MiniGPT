
import torch

from bigram import BigramLanguageModel
from dataset import tokenizer


# Configuration
vocab_size = tokenizer.vocab_size

# Initialize model
model = BigramLanguageModel(vocab_size)

# Load trained weights
model.load_state_dict(
    torch.load("models/bigram_model.pth", map_location="cpu")
)

model.eval()

# Starting prompt: ROMEO:
prompt = "ROMEO:"

# Encode prompt into token IDs
input_ids = tokenizer.encode(prompt)

# Convert into PyTorch tensor
context = torch.tensor(
    [input_ids],
    dtype=torch.long
)

# Generate text
generated = model.generate(
    context,
    max_new_tokens=500
)

# Decode generated token IDs
output = tokenizer.decode(generated[0].tolist())

print("\nGenerated Text:\n")
print(output)
