
import torch
import torch.nn as nn


class TokenPositionalEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim, block_size):

        super().__init__()

        # Token Embedding Layer
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # Positional Embedding Layer
        self.position_embedding = nn.Embedding(
            block_size,
            embedding_dim
        )

        self.block_size = block_size

    def forward(self, token_ids):

        # Get sequence length
        sequence_length = token_ids.shape[1]

        # Validate sequence length
        if sequence_length > self.block_size:
            raise ValueError("Sequence length exceeds block size")

        # Token Embeddings
        token_embeddings = self.token_embedding(token_ids)

        # Generate Position Indices
        positions = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        # Positional Embeddings
        position_embeddings = self.position_embedding(positions)

        # Combine both embeddings
        embeddings = token_embeddings + position_embeddings

        return embeddings


# Testing
if __name__ == "__main__":

    vocab_size = 65
    embedding_dim = 16
    block_size = 8

    token_ids = torch.tensor([
        [18, 47, 56, 57, 58],
        [15, 47, 58, 47, 64]
    ])

    embedding = TokenPositionalEmbedding(
        vocab_size,
        embedding_dim,
        block_size
    )

    output = embedding(token_ids)

    print("Token IDs Shape:", token_ids.shape)
    print("Output Embeddings Shape:", output.shape)

    total_parameters = sum(
        p.numel() for p in embedding.parameters()
    )

    print("Number of Parameters:", total_parameters)

    print(
        "Shape Verification:",
        output.shape == (2, 5, 16)
    )
