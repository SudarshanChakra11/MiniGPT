
import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        # Embedding table
        self.token_embedding_table = nn.Embedding(
            vocab_size, vocab_size
        )

    def forward(self, idx, targets=None):

        # Convert token IDs into logits
        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            # Reshape logits and targets
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            # Calculate cross entropy loss
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Get predictions
            logits, loss = self(idx)

            # Select last time step
            logits = logits[:, -1, :]

            # Convert logits into probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample next token
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append next token
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
