
import torch
import torch.nn as nn

from positional_embedding import TokenPositionalEmbedding
from transformer_stack import TransformerStack
from final_layer_norm import FinalLayerNorm
from language_model_head import LanguageModelHead


class GPTModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        block_size,
        num_layers
    ):

        super().__init__()

        # 1. Token + Positional Embeddings
        self.embedding = TokenPositionalEmbedding(
            vocab_size,
            embedding_dim,
            block_size
        )

        # 2. Multiple Transformer Blocks
        self.transformer_stack = TransformerStack(
            embedding_dim,
            num_heads,
            block_size,
            num_layers
        )

        # 3. Final Layer Normalization
        self.final_norm = FinalLayerNorm(
            embedding_dim
        )

        # 4. Language Model Head
        self.lm_head = LanguageModelHead(
            embedding_dim,
            vocab_size
        )

    def forward(self, token_ids):

        # Step 1: Generate embeddings
        x = self.embedding(token_ids)

        # Step 2: Process through Transformer Blocks
        x = self.transformer_stack(x)

        # Step 3: Final Layer Normalization
        x = self.final_norm(x)

        # Step 4: Generate vocabulary logits
        logits = self.lm_head(x)

        return logits


# Testing
if __name__ == "__main__":

    # Model Configuration
    vocab_size = 65
    embedding_dim = 16
    num_heads = 4
    block_size = 8
    num_layers = 2

    batch_size = 2
    sequence_length = 5

    # Sample Input Token IDs
    token_ids = torch.tensor([
        [18, 47, 56, 57, 58],
        [15, 47, 58, 47, 64]
    ])

    # Initialize GPT Model
    model = GPTModel(
        vocab_size,
        embedding_dim,
        num_heads,
        block_size,
        num_layers
    )

    # Forward Pass
    logits = model(token_ids)

    print("Input Token IDs Shape:", token_ids.shape)
    print("Output Logits Shape:", logits.shape)

    # Parameter Count
    total_parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("Total Parameters:", total_parameters)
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

    # Gradient Flow Verification
    loss = logits.mean()

    loss.backward()

    print(
        "All Parameter Gradients Exist:",
        all(
            p.grad is not None
            for p in model.parameters()
            if p.requires_grad
        )
    )
