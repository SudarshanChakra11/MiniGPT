
import torch
import torch.nn as nn

from layer_normalization import LayerNormalization


class FinalLayerNorm(nn.Module):

    def __init__(self, embedding_dim):

        super().__init__()

        self.norm = LayerNormalization(embedding_dim)

    def forward(self, x):

        output = self.norm(x)

        return output


# Testing
if __name__ == "__main__":

    batch_size = 2
    sequence_length = 5
    embedding_dim = 16

    # Random input
    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    # Initialize Final LayerNorm
    final_norm = FinalLayerNorm(embedding_dim)

    # Forward Pass
    output = final_norm(x)

    print("Input Shape:", x.shape)
    print("Output Shape:", output.shape)

    # Parameter Count
    total_parameters = sum(
        p.numel() for p in final_norm.parameters()
    )

    print("Number of Parameters:", total_parameters)

    # Mean and Variance
    print("Output Mean:", output.mean(dim=-1))
    print("Output Variance:", output.var(dim=-1, unbiased=False))

    # Shape Verification
    print(
        "Shape Verification:",
        x.shape == output.shape
    )
