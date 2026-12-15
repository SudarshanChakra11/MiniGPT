
import torch
import torch.nn as nn

# ----------------------------------
# 1. Sample Configuration
# ----------------------------------

batch_size = 4
block_size = 8
vocab_size = 65

# ----------------------------------
# 2. Create Dummy Logits
# ----------------------------------

logits = torch.randn(
    batch_size,
    block_size,
    vocab_size
)

# ----------------------------------
# 3. Create Target Token IDs
# ----------------------------------

targets = torch.randint(
    0,
    vocab_size,
    (batch_size, block_size)
)

print("Original Logits Shape:", logits.shape)
print("Original Targets Shape:", targets.shape)

# ----------------------------------
# 4. Flatten Logits and Targets
# ----------------------------------

B, T, C = logits.shape

logits = logits.view(B * T, C)
targets = targets.view(B * T)

print("Flattened Logits Shape:", logits.shape)
print("Flattened Targets Shape:", targets.shape)

# ----------------------------------
# 5. Calculate Cross-Entropy Loss
# ----------------------------------

criterion = nn.CrossEntropyLoss()

loss = criterion(logits, targets)

print("Cross-Entropy Loss:", loss.item())
