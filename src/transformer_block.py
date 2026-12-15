
import torch
import torch.nn as nn

from multi_head_attention import MultiHeadAttention
from feed_forward import FeedForward
from layer_normalization import LayerNormalization


class TransformerBlock(nn.Module):

    def __init__(self, embedding_dim, num_heads, block_size):

        super().__init__()

        # First sublayer: Multi-Head Self-Attention
        self.norm1 = LayerNormalization(embedding_dim)

        self.attention = MultiHeadAttention(
            embedding_dim,
            num_heads,
            block_size
        )

        # Second sublayer: Feed-Forward Network
        self.norm2 = LayerNormalization(embedding_dim)

        self.feed_forward = FeedForward(embedding_dim)

    def forward(self, x):

        # Pre-LayerNorm Attention + Residual Connection
        x = x + self.attention(self.norm1(x))

        # Pre-LayerNorm FFN + Residual Connection
        x = x + self.feed_forward(self.norm2(x))

        return x


# Testing
if __name__ == "__main__":

    batch_size = 2
    sequence_length = 5
    embedding_dim = 16
    num_heads = 4
    block_size = 8

    # Create random input
    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim,
        requires_grad=True
    )

    # Initialize Transformer Block
    transformer = TransformerBlock(
        embedding_dim,
        num_heads,
        block_size
    )

    # Forward Pass
    output = transformer(x)

    print("Input Shape:", x.shape)
    print("Output Shape:", output.shape)

    # Parameter Count
    total_parameters = sum(
        p.numel() for p in transformer.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in transformer.parameters()
        if p.requires_grad
    )

    print("Number of Parameters:", total_parameters)
    print("Trainable Parameters:", trainable_parameters)

    # Tensor Dimension Verification
    print(
        "Shape Verification:",
        x.shape == output.shape
    )

    # Gradient Flow Testing
    loss = output.mean()

    loss.backward()

    print("Loss:", loss.item())

    print(
        "Input Gradient Exists:",
        x.grad is not None
    )

    # Check gradients of all trainable parameters
    gradients_exist = all(
        p.grad is not None
        for p in transformer.parameters()
        if p.requires_grad
    )

    print(
        "All Parameter Gradients Exist:",
        gradients_exist
    )
