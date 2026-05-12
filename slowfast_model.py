import torch
import torch.nn as nn
from torchvision.models.video import r3d_18

def load_slowfast_model(weights_path=None):
    model = r3d_18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 3)  # 3 classes (Violence, NonViolence, Weaponized)

    if weights_path:
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        print("🔥 SlowFast model weights loaded successfully!")

    model.eval()
    return model
