
import torch
import torch.nn as nn


class LayerNormalization(nn.Module):

    def __init__(self, embedding_dim):
        super().__init__()

        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        return self.layer_norm(x)


# Testing
if __name__ == "__main__":

    batch_size = 2
    sequence_length = 5
    embedding_dim = 16

    x = torch.randn(batch_size, sequence_length, embedding_dim)

    layer_norm = LayerNormalization(embedding_dim)

    output = layer_norm(x)

    print("Input Shape:", x.shape)
    print("Output Shape:", output.shape)

    print("Number of Parameters:",
          sum(p.numel() for p in layer_norm.parameters()))

    print("Output Mean:", output.mean(dim=-1))
    print("Output Variance:", output.var(dim=-1, unbiased=False))
