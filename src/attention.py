
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class CausalSelfAttention(nn.Module):

    def __init__(self, embedding_dim, block_size):
        super().__init__()

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        batch_size, sequence_length, embedding_dim = x.shape

        # Generate Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Scale scores
        scores = scores / math.sqrt(embedding_dim)

        # Apply causal mask
        scores = scores.masked_fill(
            self.mask[:sequence_length, :sequence_length] == 0, # type: ignore
            float('-inf')
        )

        # Apply softmax
        weights = F.softmax(scores, dim=-1)

        # Calculate output
        output = weights @ V

        return output


# Testing
batch_size = 2
sequence_length = 5
embedding_dim = 16
block_size = 8

x = torch.randn(batch_size, sequence_length, embedding_dim)

attention = CausalSelfAttention(embedding_dim, block_size)

output = attention(x)

print("Input Shape:", x.shape)
print("Output Shape:", output.shape)
print("Number of Parameters:", sum(p.numel() for p in attention.parameters()))
