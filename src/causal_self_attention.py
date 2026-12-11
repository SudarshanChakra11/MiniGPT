
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Configuration
batch_size = 2
sequence_length = 5
embedding_dim = 16

# Random input
x = torch.randn(batch_size, sequence_length, embedding_dim)

# Linear layers
query_layer = nn.Linear(embedding_dim, embedding_dim)
key_layer = nn.Linear(embedding_dim, embedding_dim)
value_layer = nn.Linear(embedding_dim, embedding_dim)

# Generate Q, K, V
Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

# Calculate attention scores
scores = Q @ K.transpose(-2, -1)

# Scale scores
scores = scores / math.sqrt(embedding_dim)

# Create causal mask
mask = torch.tril(torch.ones(sequence_length, sequence_length))

# Block future tokens
scores = scores.masked_fill(mask == 0, float('-inf'))

# Apply Softmax
attention_weights = F.softmax(scores, dim=-1)

# Calculate attention output
output = attention_weights @ V

# Display results
print("Causal Mask:")
print(mask)

print("\nAttention Weights:")
print(attention_weights)

print("\nOutput Shape:", output.shape)
