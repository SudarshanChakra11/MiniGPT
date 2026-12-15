
import torch
import torch.nn as nn

from transformer_block import TransformerBlock


class TransformerStack(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        block_size,
        num_layers
    ):

        super().__init__()

        # Create multiple Transformer Blocks
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    embedding_dim,
                    num_heads,
                    block_size
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):

        # Pass input through all Transformer Blocks
        output = self.blocks(x)

        return output


# Testing
if __name__ == "__main__":

    # Configuration
    batch_size = 2
    sequence_length = 5
    embedding_dim = 16
    num_heads = 4
    block_size = 8
    num_layers = 2

    # Create random input
    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim,
        requires_grad=True
    )

    # Initialize Transformer Stack
    transformer_stack = TransformerStack(
        embedding_dim,
        num_heads,
        block_size,
        num_layers
    )

    # Forward Pass
    output = transformer_stack(x)

    # Display results
    print("Input Shape:", x.shape)
    print("Output Shape:", output.shape)

    print("Number of Transformer Blocks:", num_layers)

    # Parameter Count
    total_parameters = sum(
        p.numel()
        for p in transformer_stack.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in transformer_stack.parameters()
        if p.requires_grad
    )

    print("Number of Parameters:", total_parameters)
    print("Trainable Parameters:", trainable_parameters)

    # Shape Verification
    print(
        "Shape Verification:",
        x.shape == output.shape
    )

    # Gradient Flow Testing
    loss = output.mean()

    loss.backward()

    print(
        "Input Gradient Exists:",
        x.grad is not None
    )

    gradients_exist = all(
        p.grad is not None
        for p in transformer_stack.parameters()
        if p.requires_grad
    )

    print(
        "All Parameter Gradients Exist:",
        gradients_exist
    )
