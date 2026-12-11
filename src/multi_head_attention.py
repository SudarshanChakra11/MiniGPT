
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, block_size):

        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.projection = nn.Linear(embedding_dim, embedding_dim)

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        # Generate Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Split into multiple heads
        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Calculate attention scores
        scores = Q @ K.transpose(-2, -1)

        # Scale attention scores
        scores = scores / math.sqrt(self.head_dim)

        # Apply causal mask
        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float('-inf')
        )

        # Apply softmax
        weights = F.softmax(scores, dim=-1)

        # Calculate attention output
        output = weights @ V

        # Combine attention heads
        output = output.transpose(1, 2).contiguous()
        output = output.view(B, T, C)

        # Final linear projection
        output = self.projection(output)

        return output


# Testing
batch_size = 2
sequence_length = 5
embedding_dim = 16
num_heads = 4
block_size = 8

x = torch.randn(batch_size, sequence_length, embedding_dim)

attention = MultiHeadAttention(
    embedding_dim,
    num_heads,
    block_size
)

output = attention(x)

print("Input Shape:", x.shape)
print("Number of Heads:", num_heads)
print("Head Dimension:", attention.head_dim)
print("Output Shape:", output.shape)

print(
    "Number of Parameters:",
    sum(p.numel() for p in attention.parameters())
)
