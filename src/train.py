
import torch
import torch.nn as nn
from pathlib import Path

from dataset import get_batch, tokenizer
from gpt_model import GPTModel


# ----------------------------------
# 1. Configuration
# ----------------------------------

vocab_size = tokenizer.vocab_size

embedding_dim = 16
num_heads = 4
block_size = 8
num_layers = 2

learning_rate = 0.001
weight_decay = 0.01

max_iters = 1000
eval_interval = 100
eval_iters = 50

torch.manual_seed(42)


# ----------------------------------
# 2. Initialize Model
# ----------------------------------

model = GPTModel(
    vocab_size,
    embedding_dim,
    num_heads,
    block_size,
    num_layers
)

print("GPT Model Initialized!")

print(
    "Total Parameters:",
    sum(p.numel() for p in model.parameters())
)


# ----------------------------------
# 3. Loss and Optimizer
# ----------------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate,
    weight_decay=weight_decay
)


# ----------------------------------
# 4. Estimate Train and Val Loss
# ----------------------------------

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):

            X, Y = get_batch(split)

            logits = model(X)

            B, T, C = logits.shape

            loss = criterion(
                logits.reshape(B * T, C),
                Y.reshape(B * T)
            )

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ----------------------------------
# 5. Training Loop
# ----------------------------------

best_val_loss = float("inf")

print("\nStarting GPT Training...\n")

for iteration in range(max_iters):

    # Evaluate periodically

    if iteration % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step: {iteration:4d} | "
            f"Train Loss: {losses['train']:.4f} | "
            f"Val Loss: {losses['val']:.4f}"
        )

        # Save best model

        if losses["val"] < best_val_loss:

            best_val_loss = losses["val"]

            torch.save(
                model.state_dict(),
                "models/best_gpt_model.pth"
            )

            print("Best model checkpoint saved!")


    # Get training batch

    X, Y = get_batch("train")

    # Forward pass

    logits = model(X)

    B, T, C = logits.shape

    # Calculate loss

    loss = criterion(
        logits.reshape(B * T, C),
        Y.reshape(B * T)
    )

    # Backpropagation

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    # Update parameters

    optimizer.step()


# ----------------------------------
# 6. Final Evaluation
# ----------------------------------

final_losses = estimate_loss()

print("\nGPT Training Completed!")

print("Final Train Loss:", final_losses["train"])
print("Final Validation Loss:", final_losses["val"])


# ----------------------------------
# 7. Save Final Model
# ----------------------------------

project_root = Path(__file__).resolve().parent.parent

model_dir = project_root / "models"
model_dir.mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    model_dir / "final_gpt_model.pth"
)

print("\nFinal GPT model saved successfully!")
