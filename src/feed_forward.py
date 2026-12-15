
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, embedding_dim):
        super().__init__()

        self.network = nn.Sequential(

            # Expand embedding dimension
            nn.Linear(embedding_dim, 4 * embedding_dim),

            # Apply activation
            nn.GELU(),

            # Project back to original dimension
            nn.Linear(4 * embedding_dim, embedding_dim)
        )

    def forward(self, x):
        return self.network(x)


# Testing
if __name__ == "__main__":

    batch_size = 2
    sequence_length = 5
    embedding_dim = 16

    x = torch.randn(batch_size, sequence_length, embedding_dim)

    ffn = FeedForward(embedding_dim)

    output = ffn(x)

    print("Input Shape:", x.shape)
    print("Output Shape:", output.shape)

    print(
        "Number of Parameters:",
        sum(p.numel() for p in ffn.parameters())
    )
