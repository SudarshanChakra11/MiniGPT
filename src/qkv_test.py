
import torch
import torch.nn as nn

# Configuration
batch_size = 2
sequence_length = 5
embedding_dim = 16

# Sample input embeddings
x = torch.randn(batch_size, sequence_length, embedding_dim)

# Create linear layers
query_layer = nn.Linear(embedding_dim, embedding_dim)
key_layer = nn.Linear(embedding_dim, embedding_dim)
value_layer = nn.Linear(embedding_dim, embedding_dim)

# Generate Query, Key and Value
Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

# Display shapes
print("Input Shape:", x.shape)
print("Query Shape:", Q.shape)
print("Key Shape:", K.shape)
print("Value Shape:", V.shape)
