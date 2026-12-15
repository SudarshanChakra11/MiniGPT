
import torch
import torch.nn as nn

# ----------------------------------
# 1. Create a Simple Model
# ----------------------------------

model = nn.Linear(10, 5)

# ----------------------------------
# 2. Initialize AdamW Optimizer
# ----------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)

# ----------------------------------
# 3. Create Dummy Input
# ----------------------------------

x = torch.randn(4, 10)

# Target values
target = torch.randn(4, 5)

# ----------------------------------
# 4. Forward Pass
# ----------------------------------

output = model(x)

# ----------------------------------
# 5. Calculate Loss
# ----------------------------------

criterion = nn.MSELoss()

loss = criterion(output, target)

print("Initial Loss:", loss.item())

# ----------------------------------
# 6. Backpropagation
# ----------------------------------

optimizer.zero_grad()

loss.backward()

# ----------------------------------
# 7. Update Parameters
# ----------------------------------

optimizer.step()

print("Optimizer:", type(optimizer).__name__)
print("Updated Parameters Successfully!")
