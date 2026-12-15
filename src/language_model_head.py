
import torch
import torch.nn as nn


class LanguageModelHead(nn.Module):

    def __init__(self, embedding_dim, vocab_size):

        super().__init__()

        # Linear projection from embedding dimension to vocabulary size
        self.linear = nn.Linear(
            embedding_dim,
            vocab_size
        )

    def forward(self, x):

        # Generate vocabulary logits
        logits = self.linear(x)

        return logits


# Testing
if __name__ == "__main__":

    # Configuration
    batch_size = 2
    sequence_length = 5
    embedding_dim = 16
    vocab_size = 65

    # Simulated final hidden representations
    x = torch.randn(
        batch_size,
        sequence_length,
        embedding_dim
    )

    # Initialize Language Model Head
    lm_head = LanguageModelHead(
        embedding_dim,
        vocab_size
    )

    # Forward Pass
    logits = lm_head(x)

    print("Input Shape:", x.shape)
    print("Output Logits Shape:", logits.shape)

    # Parameter Count
    total_parameters = sum(
        p.numel()
        for p in lm_head.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in lm_head.parameters()
        if p.requires_grad
    )

    print("Number of Parameters:", total_parameters)
    print("Trainable Parameters:", trainable_parameters)

    # Shape Verification
    expected_shape = (
        batch_size,
        sequence_length,
        vocab_size
    )

    print(
        "Shape Verification:",
        logits.shape == expected_shape
    )

    # Next Token Prediction
    next_token_logits = logits[:, -1, :]

    predicted_tokens = torch.argmax(
        next_token_logits,
        dim=-1
    )

    print("Next Token Logits Shape:", next_token_logits.shape)
    print("Predicted Token IDs:", predicted_tokens)
