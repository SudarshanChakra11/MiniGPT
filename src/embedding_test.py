
import torch
import torch.nn as nn

# Vocabulary size
vocab_size = 65

# Embedding dimension
embedding_dim = 16

# Create embedding layer
embedding = nn.Embedding(vocab_size, embedding_dim)

# Sample token IDs
token_ids = torch.tensor([18, 47, 56, 57, 58])

# Convert token IDs into embeddings
token_embeddings = embedding(token_ids)

print("Token IDs:")
print(token_ids)

print("\nToken Embeddings:")
print(token_embeddings)

print("\nEmbedding Shape:")
print(token_embeddings.shape)
