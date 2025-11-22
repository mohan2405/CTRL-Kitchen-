import torch
import torch.nn as nn
from torchvision import transforms, models
import cv2, os, glob
import numpy as np
from shutil import copy2

model = models.efficientnet_b0(weights=None)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_ftrs, 1)
model.load_state_dict(torch.load("fresh_vs_stale.pt", weights_only=True))
model.cuda()
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224,224))
])

stale_src = "dataset_2class/Stale"
mid_dst = "dataset_3class/MidRotten"
rot_dst = "dataset_3class/Rotten"

os.makedirs(mid_dst, exist_ok=True)
os.makedirs(rot_dst, exist_ok=True)

threshold = 0.92

def predict(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print("Skipping unreadable file:", img_path)
        return None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224,224))
    img = transform(img).unsqueeze(0).cuda()

    with torch.no_grad():
        out = model(img)
        score = torch.sigmoid(out).item()

    return score

# Collect all images inside stale folders
image_paths = glob.glob(os.path.join(stale_src, "**", "*.*"), recursive=True)

for path in image_paths:
    if not path.lower().endswith((".jpg", ".jpeg", ".png")):
        continue

    score = predict(path)
    if score is None:
        continue

    if score < threshold:
        copy2(path, os.path.join(mid_dst, os.path.basename(path)))
    else:
        copy2(path, os.path.join(rot_dst, os.path.basename(path)))

print("Auto-splitting done!")
