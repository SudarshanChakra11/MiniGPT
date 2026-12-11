
import torch
import torch.nn as nn
import os

from dataset import get_batch, batch_size, block_size, tokenizer
from bigram import BigramLanguageModel


# Configuration
max_iters = 5000
eval_interval = 500
eval_iters = 100
learning_rate = 0.01

vocab_size = tokenizer.vocab_size

# Reproducibility
torch.manual_seed(42)


# Initialize model
model = BigramLanguageModel(vocab_size)

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


# Estimate training and validation loss
@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(split)

            logits, loss = model(X, Y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# Training loop
print("Starting Bigram Model Training...\n")

for iteration in range(max_iters):

    # Evaluate model periodically
    if iteration % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step: {iteration:4d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Val Loss: {losses['val']:.4f}"
        )

    # Get training batch
    X, Y = get_batch("train")

    # Forward pass
    logits, loss = model(X, Y)

    # Reset gradients
    optimizer.zero_grad(set_to_none=True)

    # Backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()


# Final evaluation
final_losses = estimate_loss()

print("\nTraining completed!")

print("Final Train Loss:", final_losses["train"])
print("Final Validation Loss:", final_losses["val"])


# Save trained model
os.makedirs("models", exist_ok=True)

torch.save(
    model.state_dict(),
    "models/bigram_model.pth"
)

print("\nModel saved successfully!")
