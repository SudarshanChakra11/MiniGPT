
import torch
from bigram import BigramLanguageModel

# Dataset configuration
vocab_size = 65
batch_size = 4
block_size = 8

# Create sample input and target batches
x = torch.randint(0, vocab_size, (batch_size, block_size))
y = torch.randint(0, vocab_size, (batch_size, block_size))

# Initialize model
model = BigramLanguageModel(vocab_size)

# Forward pass
logits, loss = model(x, y)

print("Input shape:", x.shape)
print("Target shape:", y.shape)
print("Logits shape:", logits.shape)
print("Loss:", loss.item())

# Test generation
generated = model.generate(
    idx=torch.zeros((1, 1), dtype=torch.long),
    max_new_tokens=20
)

print("Generated token IDs:", generated)
