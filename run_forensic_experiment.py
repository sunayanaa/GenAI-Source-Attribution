# -----------------------------------------------------------------------------
# Filename: run_forensic_experiment.py
# ver 1.0
# Description:
#   - Main Experiment Pipeline for IJCV Paper.
#   - Trains MobileNetV3 on [SDXL, Midjourney, DALLE3].
#   - Implements "Compression-Resistant Loss" via augmentation.
# -----------------------------------------------------------------------------

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import random
from sklearn.model_selection import train_test_split
from io import BytesIO
import time

from google.colab import drive

# ==========================================
# 0. CONNECT TO DRIVE
# ==========================================

if not os.path.exists('/content/drive'):
    print("Mounting Google Drive...")
    drive.mount('/content/drive')

# ==========================================
# 1. CONFIGURATION
# ==========================================
DATA_DIR = "/content/drive/MyDrive/IJCV_Paper_Experiments/dataset"
CLASSES = ["SDXL", "Midjourney", "DALLE3"]
BATCH_SIZE = 64
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🚀 Starting Experiment on {DEVICE}...")

# ==========================================
# 2. DATASET WITH RESIDUAL EXTRACTION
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
        """Simulates WhatsApp/Telegram compression"""
        buffer = BytesIO()
        img.save(buffer, "JPEG", quality=quality)
        buffer.seek(0)
        return Image.open(buffer)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]
        
        try:
            img = Image.open(path).convert("RGB")
            
            # A. Curriculum Learning: Random Compression (The "Robustness" part)
            if self.jpeg_aug:
                # Random QF between 50 (Aggressive) and 95 (Clean)
                qf = random.randint(50, 95) 
                img = self.jpeg_compression(img, qf)

            # B. CRITICAL NOVELTY: High-Frequency Residual Extraction
            # R = I - GaussianBlur(I)
            to_tensor = transforms.ToTensor()
            img_t = to_tensor(img)
            
            # Apply Gaussian Blur to estimate the "content"
            blur_t = transforms.GaussianBlur(kernel_size=5, sigma=1.0)(img_t)
            
            # Subtract content to leave only the "noise fingerprint"
            residual = img_t - blur_t
            
            # Normalize residuals (scaling up the noise to be visible to the model)
            residual = (residual - residual.mean()) / (residual.std() + 1e-6)
            
            # Resize to standard input
            residual = transforms.Resize((224, 224), antialias=True)(residual)

            return residual, label
            
        except Exception as e:
            # Handle any remaining corrupt files gracefully
            return torch.zeros(3, 224, 224), label

# ==========================================
# 3. SETUP & EXECUTION
# ==========================================
def run_training():
    # --- Step 1: Gather Data ---
    print("\n[1/4] Indexing Dataset files...")
    files, labels = [], []
    
    for idx, cls_name in enumerate(CLASSES):
        path = os.path.join(DATA_DIR, cls_name)
        if not os.path.exists(path): 
            print(f"   ⚠️ Folder {cls_name} missing!")
            continue
            
        # Get all valid images
        imgs = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Cap at 2000 to keep training balanced and fast
        limit = 2000
        if len(imgs) > limit: imgs = imgs[:limit]
            
        files.extend(imgs)
        labels.extend([idx] * len(imgs))
        print(f"   Loaded {len(imgs)} images for class: {cls_name}")

    if len(files) == 0:
        print("Error: No images found. Check Drive paths.")
        return

    # --- Step 2: Split Data ---
    print(f"\n[2/4] Splitting Data (80% Train / 20% Val)...")
    X_train, X_test, y_train, y_test = train_test_split(files, labels, test_size=0.2, stratify=labels, random_state=42)
    
    # Create Datasets
    # Note: jpeg_aug=True for Training implements the "Compression-Resistant" training
    train_ds = ForensicDataset(X_train, y_train, jpeg_aug=True)
    test_ds = ForensicDataset(X_test, y_test, jpeg_aug=False) # Validation on clean images first
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # --- Step 3: Model Setup ---
    print("\n[3/4] Initializing MobileNetV3 (Lightweight)...")
    model = models.mobilenet_v3_large(pretrained=True)
    # Adjust final layer for our 3 classes
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    model = model.to(DEVICE)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    # --- Step 4: Training Loop ---
    print("\n[4/4] Starting Training...")
    start_time = time.time()
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
            
            if i % 10 == 0:
                print(f"\r   Epoch {epoch+1}/{EPOCHS} [Batch {i}/{len(train_loader)}] Loss: {loss.item():.4f}", end="")
        
        # Epoch Stats
        epoch_acc = 100 * correct / total
        epoch_loss = running_loss / len(train_loader)
        print(f"\r   Epoch {epoch+1}/{EPOCHS} | Avg Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}%")

    total_time = time.time() - start_time
    print(f"\nTraining Complete in {total_time/60:.1f} minutes.")
    
    # Save Model
    save_path = "/content/drive/MyDrive/IJCV_Paper_Experiments/forensic_model_v1.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")
    
    return model

# Run the training
if __name__ == "__main__":
    trained_model = run_training()