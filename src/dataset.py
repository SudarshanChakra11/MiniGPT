
from pathlib import Path

# Get the project root directory
project_root = Path(__file__).resolve().parent.parent

# Define the dataset file path
dataset_path = project_root / "data" / "input.txt"

# Load the dataset
with open(dataset_path, "r", encoding="utf-8") as file:
    text = file.read()

# Display dataset information
print("Dataset loaded successfully!")
print("Total characters:", len(text))
print("\nDataset preview:")
print(text[:200])
