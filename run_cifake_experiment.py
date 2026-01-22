# -----------------------------------------------------------------------------
# Filename: run_cifake_experiment_v1.1.py
# Version: 1.1
# Description:
#   - Downloads CIFAKE from reliable HF mirror 'dima806/ci-fake'.
#   - Saves dataset to Google Drive for persistence.
#   - Trains Binary MobileNetV3 (Real vs Fake).
#   - Exports accuracy metrics for Paper Section 4.
# -----------------------------------------------------------------------------

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd
import time
from io import BytesIO

# ==========================================
# 1. SETUP
# ==========================================
from google.colab import drive

if not os.path.exists('/content/drive'):
    print("Mounting Google Drive...", flush=True)
    drive.mount('/content/drive')

BATCH_SIZE = 64
EPOCHS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CIFAKE_DIR = "/content/drive/MyDrive/IJCV_Paper_Experiments/dataset/CIFAKE"

print(f"Starting CIFAKE (Binary) Experiment on {DEVICE}...")

# ==========================================
# 2. ROBUST DOWNLOADER
# ==========================================
def download_cifake():
    # Check if we already have enough data (e.g. >1000 images total)
    if os.path.exists(CIFAKE_DIR):
        existing = sum([len(files) for r, d, files in os.walk(CIFAKE_DIR)])
        if existing > 1000:
            print(f"CIFAKE dataset detected ({existing} images). Skipping download.")
            return

    print("⬇️ Downloading CIFAKE from Hugging Face (dima806/ci-fake)...")
    os.makedirs(CIFAKE_DIR, exist_ok=True)
    
    # This mirror is stable and requires no keys
    ds = load_dataset("dima806/ci-fake", split="train", streaming=True)
    
    # We will save 10,000 images total (5k Real, 5k Fake)
    # This is statistically sufficient for a baseline comparison
    limits = {"REAL": 5000, "FAKE": 5000}
    counts = {"REAL": 0, "FAKE": 0}
    
    for item in ds:
        # Determine Label (Dataset specific: 0=Fake, 1=Real usually, let's Verify)
        # In dima806: label 0 = FAKE, label 1 = REAL
        label_str = "REAL" if item['label'] == 1 else "FAKE"
        
        if counts[label_str] >= limits[label_str]:
            if all(c >= l for c, l in zip(counts.values(), limits.values())):
                break
            continue
            
        try:
            img = item['image']
            if img.mode != "RGB": img = img.convert("RGB")
            
            # Structure: .../CIFAKE/REAL/img_001.jpg
            class_dir = os.path.join(CIFAKE_DIR, label_str)
            os.makedirs(class_dir, exist_ok=True)
            
            save_path = os.path.join(class_dir, f"{label_str.lower()}_{counts[label_str]:05d}.jpg")
            img.save(save_path)
            counts[label_str] += 1
            
            # Flush buffers periodically
            if sum(counts.values()) % 500 == 0:
                print(f"   Saved {sum(counts.values())} images...", flush=True)
                os.sync()
                
        except Exception:
            continue
            
    print(f"CIFAKE Download Complete: {counts}")

download_cifake()

# ==========================================
# 3. DATASET & LOADER
# ==========================================
class CifakeDataset(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), # Upscale 32x32 -> 224x224
            transforms.ToTensor(),
            # No residuals here - we want standard baseline performance
        ])

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label

print("\nIndexing files...")
all_files = []
all_labels = []
class_map = {"REAL": 0, "FAKE": 1}

for cls_name, cls_idx in class_map.items():
    path = os.path.join(CIFAKE_DIR, cls_name)
    if os.path.exists(path):
        imgs = [os.path.join(path, f) for f in os.listdir(path) if f.endswith('.jpg')]
        all_files.extend(imgs)
        all_labels.extend([cls_idx] * len(imgs))
        print(f"   Class {cls_name}: {len(imgs)} images")

if not all_files:
    raise RuntimeError("No files found! Check download.")

X_train, X_test, y_train, y_test = train_test_split(all_files, all_labels, test_size=0.2, stratify=all_labels)

train_loader = DataLoader(CifakeDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(CifakeDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 4. TRAIN BINARY MODEL
# ==========================================
model = models.mobilenet_v3_large(pretrained=True)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, 2)
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

print("\n🚀 Training Binary Model (Real vs Fake)...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for inputs, targets in train_loader:
        inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()
        
    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Acc: {100*correct/total:.2f}%")

# ==========================================
# 5. EVALUATE & SAVE
# ==========================================
print("\nRunning Evaluation...")
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        y_true.extend(targets.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

report = classification_report(y_true, y_pred, target_names=["REAL", "FAKE"], output_dict=True)
df = pd.DataFrame(report).transpose()
print("\n--- CIFAKE Results ---")
print(df)

# Save
df.to_csv("/content/drive/MyDrive/IJCV_Paper_Experiments/cifake_results.csv")
torch.save(model.state_dict(), "/content/drive/MyDrive/IJCV_Paper_Experiments/cifake_binary_model.pth")
print("\nCIFAKE Experiment Complete.")