
import torch
from pathlib import Path

from gpt_model import GPTModel
from tokenizer import CharTokenizer
from config import (
    VOCAB_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    BLOCK_SIZE,
    NUM_LAYERS,
    MODEL_PATH
)


# 1. Autoregressive Text Generation
def generate_text(model, idx, max_new_tokens):

    # Disable gradient calculation
    with torch.no_grad():

        for step in range(max_new_tokens):

            # Crop input to maximum context length
            idx_cond = idx[:, -BLOCK_SIZE:]

            # Get model predictions
            logits = model(idx_cond)

            # Get logits of the last token
            logits = logits[:, -1, :]

            # Debug: Inspect top 10 predictions
            if step == 0:

                probabilities = torch.softmax(logits, dim=-1)

                top_probs, top_indices = torch.topk(
                    probabilities[0],
                    k=10
                )

                print("\nTop 10 Predictions:")

                for prob, token_id in zip(top_probs, top_indices):

                    token_id = token_id.item()

                    print(
                        "Token ID:", token_id,
                        "| Character:", repr(tokenizer.decode([token_id])),
                        "| Probability:", round(prob.item(), 4)
                    )

            # Select the most likely next token
            next_token = torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

            # Debug: Inspect first 15 predictions
            if step < 15:

                next_token_id = next_token.item()

                print(
                    "Predicted Token ID:",
                    next_token_id,
                    "| Character:",
                    repr(tokenizer.decode([next_token_id]))
                )

            # Append predicted token
            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

    return idx


# 2. Device Configuration
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# 3. Load Dataset
data_path = Path("data/input.txt")
text = data_path.read_text(encoding="utf-8")


# 4. Initialize Tokenizer
tokenizer = CharTokenizer(text)


# 5. Tokenizer Verification
print("\nTokenizer Verification:")
print("Vocabulary Size:", tokenizer.vocab_size)
print("ROMEO: Token IDs:", tokenizer.encode("ROMEO:"))
print("Newline Token ID:", tokenizer.stoi["\n"])
print(
    "Round Trip:",
    tokenizer.decode(tokenizer.encode("ROMEO:"))
)


# 6. Initialize GPT Model
model = GPTModel(
    VOCAB_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    BLOCK_SIZE,
    NUM_LAYERS
).to(device)


# 7. Load Trained Checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint)


# 8. Evaluation Mode
model.eval()


# 9. Display Model Information
print("\nGPT Model Loaded Successfully!")
print("Device:", device)
print("Vocabulary Size:", tokenizer.vocab_size)

print(
    "Total Parameters:",
    sum(p.numel() for p in model.parameters())
)


# 10. Seed Prompt
start_text = "ROMEO:"

encoded = tokenizer.encode(start_text)

idx = torch.tensor(
    [encoded],
    dtype=torch.long,
    device=device
)


# 11. Generate Text
generated_ids = generate_text(
    model,
    idx,
    max_new_tokens=200
)


# 12. Decode Generated Tokens
generated_text = tokenizer.decode(
    generated_ids[0].tolist()
)


# 13. Display Generated Text
print("\nGenerated Text:\n")
print(generated_text)
