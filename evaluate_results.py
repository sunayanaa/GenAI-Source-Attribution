# -----------------------------------------------------------------------------
# Filename: evaluate_results_fixed.py
# ver 1.0
# Description:
#   - Re-initializes the Dataset and Test Loader.
#   - Loads the trained 'forensic_model_v1.pth'.
#   - Generates Confusion Matrix and Classification Report.
#   - Classes are "SDXL", "Midjourney", "DALLE3"
# -----------------------------------------------------------------------------

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import pandas as pd
from sklearn.model_selection import train_test_split
from io import BytesIO
import random

# ==========================================
# 1. CONFIGURATION (Must match training)
# ==========================================
DATA_DIR = "/content/drive/MyDrive/IJCV_Paper_Experiments/dataset"
CLASSES = ["SDXL", "Midjourney", "DALLE3"]
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Starting Evaluation on {DEVICE}...")

# ==========================================
# 2. RE-DEFINE DATASET (Required for Loader)
# ==========================================
class ForensicDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None, jpeg_aug=False):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.jpeg_aug = jpeg_aug

    def __len__(self):
        return len(self.file_paths)

    def jpeg_compression(self, img, quality):
        buffer = BytesIO()
        img.save(buffer, "JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]
        
        try:
            img = Image.open(path).convert("RGB")
            
            # Note: No Augmentation during Inference/Test
            if self.jpeg_aug:
                qf = random.randint(50, 95)
                img = self.jpeg_compression(img, qf)

            # Residual Extraction
            to_tensor = transforms.ToTensor()
            img_t = to_tensor(img)
            blur_t = transforms.GaussianBlur(kernel_size=5, sigma=1.0)(img_t)
            residual = img_t - blur_t
            residual = (residual - residual.mean()) / (residual.std() + 1e-6)
            residual = transforms.Resize((224, 224), antialias=True)(residual)

            return residual, label
        except:
            return torch.zeros(3, 224, 224), label

# ==========================================
# 3. RE-CREATE TEST LOADER
# ==========================================
print("Re-indexing dataset to ensure consistent test split...")
files, labels = [], []

for idx, cls_name in enumerate(CLASSES):
    path = os.path.join(DATA_DIR, cls_name)
    if not os.path.exists(path): continue
    imgs = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    limit = 2000
    if len(imgs) > limit: imgs = imgs[:limit]
    files.extend(imgs)
    labels.extend([idx] * len(imgs))

# EXACT same split as training
X_train, X_test, y_train, y_test = train_test_split(files, labels, test_size=0.2, stratify=labels, random_state=42)

# Create Test Loader
test_ds = ForensicDataset(X_test, y_test, jpeg_aug=False)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
print(f"Test Loader ready with {len(test_ds)} images.")

# ==========================================
# 4. LOAD MODEL & EVALUATE
# ==========================================
print("Loading trained model weights...")
model = models.mobilenet_v3_large(pretrained=False)
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))

# Load weights
weight_path = "/content/drive/MyDrive/IJCV_Paper_Experiments/forensic_model_v1.pth"
if os.path.exists(weight_path):
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
else:
    raise FileNotFoundError(f"Model file not found at {weight_path}")

# Run Inference
y_true = []
y_pred = []

print("Running inference...")
with torch.no_grad():
    for inputs, targets in test_loader:
        inputs = inputs.to(DEVICE)
        outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        
        y_true.extend(targets.cpu().numpy())
        y_pred.extend(predicted.cpu().numpy())

# ==========================================
# 5. VISUALIZATION
# ==========================================

# A. Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix: Forensic Attribution')
plt.savefig("/content/drive/MyDrive/IJCV_Paper_Experiments/confusion_matrix.png")
plt.show()

# B. Classification Report
print("\n--- Detailed Performance Metrics ---")
report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True)
df_report = pd.DataFrame(report).transpose()
print(df_report)

# Save Results
df_report.to_csv("/content/drive/MyDrive/IJCV_Paper_Experiments/final_results.csv")
print("\nAll results and figures saved to Drive.")