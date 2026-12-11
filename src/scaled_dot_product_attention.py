
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# Configuration
batch_size = 2
sequence_length = 5
embedding_dim = 16

# Sample input
x = torch.randn(batch_size, sequence_length, embedding_dim)

# Linear transformations
query_layer = nn.Linear(embedding_dim, embedding_dim)
key_layer = nn.Linear(embedding_dim, embedding_dim)
value_layer = nn.Linear(embedding_dim, embedding_dim)

# Generate Q, K, V
Q = query_layer(x)
K = key_layer(x)
V = value_layer(x)

# Calculate attention scores
scores = Q @ K.transpose(-2, -1)

# Scale attention scores
scores = scores / math.sqrt(embedding_dim)

# Apply Softmax
attention_weights = F.softmax(scores, dim=-1)

# Calculate attention output
output = attention_weights @ V

# Display results
print("Attention Scores Shape:", scores.shape)
print("Attention Weights Shape:", attention_weights.shape)
print("Attention Output Shape:", output.shape)

print("\nAttention Weights:")
print(attention_weights)
