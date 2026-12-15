
# MiniGPT Configuration

# Dataset
VOCAB_SIZE = 65

# Model Architecture
EMBEDDING_DIM = 16
NUM_HEADS = 4
BLOCK_SIZE = 8
NUM_LAYERS = 2

# Training
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MAX_ITERATIONS = 1000

# Model Checkpoint
MODEL_PATH = "models/best_gpt_model.pth"

# Text Generation
MAX_NEW_TOKENS = 200
TEMPERATURE = 1.0
