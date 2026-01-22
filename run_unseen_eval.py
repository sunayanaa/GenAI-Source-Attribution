# -----------------------------------------------------------------------------
# Filename: run_unseen_eval.py
# ver 1.0
# Description: Evaluates ALL images in the UNSEEN folder.
# -----------------------------------------------------------------------------
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import numpy as np


from google.colab import drive

# 1. MOUNT DRIVE (Essential)
if not os.path.exists('/content/drive'):
    print("Mounting Google Drive...")
    drive.mount('/content/drive')
else:
    print("Drive already mounted.")


# CONFIG
BASE_DIR = "/content/drive/MyDrive/IJCV_Paper_Experiments/dataset"
MODEL_PATH = "/content/drive/MyDrive/IJCV_Paper_Experiments/forensic_model_v1.pth"
KNOWN_CLASSES = ["SDXL", "Midjourney", "DALLE3"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Starting Uncapped Final Evaluation...")

# 1. SETUP DATASETS
unseen_sources = {}

# Check UNSEEN folder
unseen_root = os.path.join(BASE_DIR, "UNSEEN")
if os.path.exists(unseen_root):
    # Grab all images (Recursive check to be safe)
    files = []
    for root, dirs, filenames in os.walk(unseen_root):
        for f in filenames:
            if f.lower().endswith(('.webp', '.jpg', '.png', '.jpeg')):
                files.append(os.path.join(root, f))
                
    if len(files) > 0:
        print(f"Found {len(files)} Imagen 3 images.")
        unseen_sources["Imagen 3"] = files # Pass list directly
    else:
        print("UNSEEN folder exists but is empty.")

# Check CIFAKE (SD 1.4)
cifake_fake = os.path.join(BASE_DIR, "CIFAKE/test/FAKE")
if os.path.exists(cifake_fake):
    # Get files list
    cifake_files = [os.path.join(cifake_fake, f) for f in os.listdir(cifake_fake) 
                    if f.lower().endswith(('.jpg', '.png'))][:1000] # Limit SD1.4 just for speed balance
    unseen_sources["Stable Diffusion 1.4"] = cifake_files

if not unseen_sources:
    print("No images found!")
    exit()

# 2. DATA LOADER (Accepts file list)
class UnseenDataset(Dataset):
    def __init__(self, file_list):
        self.files = file_list

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.files[idx]).convert("RGB")
            t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
            img_t = t(img)
            # Residual Extraction
            blur = transforms.GaussianBlur(5, 1.0)(img_t)
            res = img_t - blur
            res = (res - res.mean()) / (res.std() + 1e-6)
            res = transforms.Resize((224, 224))(res)
            return res
        except:
            return torch.zeros(3, 224, 224)

# 3. LOAD MODEL
print("   Loading model...")
model = models.mobilenet_v3_large(pretrained=False)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 3)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# 4. RUN INFERENCE
results = []
for name, source_data in unseen_sources.items():
    print(f"\nEvaluating {name} ({len(source_data)} images)...")
    ds = UnseenDataset(source_data)
    ld = DataLoader(ds, batch_size=64, num_workers=2)
    
    counts = {k: 0 for k in KNOWN_CLASSES}
    confidences = []
    
    with torch.no_grad():
        for x in ld:
            out = model(x.to(DEVICE))
            probs = F.softmax(out, dim=1)
            max_probs, preds = torch.max(probs, 1)
            confidences.extend(max_probs.cpu().numpy())
            for p in preds:
                counts[KNOWN_CLASSES[p.item()]] += 1
                
    total = len(ds)
    avg_conf = np.mean(confidences) if confidences else 0
    
    res_entry = {
        "Model": name,
        "Sample Size": total,
        "SDXL": f"{100*counts['SDXL']/total:.1f}%",
        "Midjourney": f"{100*counts['Midjourney']/total:.1f}%",
        "DALLE3": f"{100*counts['DALLE3']/total:.1f}%",
        "Avg Conf": f"{avg_conf:.4f}"
    }
    results.append(res_entry)
    print(f"   -> {res_entry}")

print("\n--- Final Statistics for Section 5.5 ---")
df = pd.DataFrame(results)
print(df)
df.to_csv("/content/drive/MyDrive/IJCV_Paper_Experiments/final_unseen_stats.csv", index=False)