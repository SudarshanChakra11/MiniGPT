
import torch
import torch.nn as nn

# Configuration
vocab_size = 65
embedding_dim = 16
block_size = 8

# Sample input token IDs (batch_size = 2, sequence_length = 5)
token_ids = torch.tensor([
    [18, 47, 56, 57, 58],
    [15, 47, 58, 47, 64]
])

# Token embedding layer
token_embedding = nn.Embedding(vocab_size, embedding_dim)

# Positional embedding layer
position_embedding = nn.Embedding(block_size, embedding_dim)

# Get token embeddings
token_embeddings = token_embedding(token_ids)

# Generate position indices
positions = torch.arange(token_ids.shape[1])

# Get positional embeddings
position_embeddings = position_embedding(positions)

# Combine both embeddings
final_embeddings = token_embeddings + position_embeddings

# Display results
print("Token IDs Shape:", token_ids.shape)
print("Token Embeddings Shape:", token_embeddings.shape)
print("Position Embeddings Shape:", position_embeddings.shape)
print("Final Embeddings Shape:", final_embeddings.shape)
