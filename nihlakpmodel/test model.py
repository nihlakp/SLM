import torch
import json

# Load configuration
with open("config.json", "r") as file:
    config = json.load(file)

print("NIHLAKP Configuration:")
print(config)

# Load trained weights
model_path = "nih lakp_model.pth"

weights = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

print("\nNIHLAKP model loaded successfully!")

print("Number of parameter tensors:", len(weights))