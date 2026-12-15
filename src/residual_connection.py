
import torch
import torch.nn as nn


class ResidualConnection(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x, sublayer_output):

        return x + sublayer_output


# Testing
if __name__ == "__main__":

    batch_size = 2
    sequence_length = 5
    embedding_dim = 16

    x = torch.randn(batch_size, sequence_length, embedding_dim)

    sublayer_output = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    residual = ResidualConnection()

    output = residual(x, sublayer_output)

    print("Input Shape:", x.shape)
    print("Sublayer Output Shape:", sublayer_output.shape)
    print("Final Output Shape:", output.shape)

    print("Number of Parameters:",
          sum(p.numel() for p in residual.parameters()))

    print("Residual Connection Verified:",
          torch.allclose(output, x + sublayer_output))
