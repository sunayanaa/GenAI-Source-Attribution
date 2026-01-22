# Robust and Lightweight Source Attribution of GenAI Images

This repository contains the official PyTorch implementation of the paper **"Robust and Lightweight Source Attribution of GenAI Images via Latent Fingerprint Reconstruction."**

This framework provides a lightweight, compression-resistant forensic classifier (MobileNetV3-Large) capable of attributing AI-generated images to their source models (SDXL, Midjourney v6, DALL-E 3) even under aggressive social media compression.

## 📂 Project Structure & Scripts

This codebase is organized to map directly to the experimental sections of the paper.

### 1. Main Training & Evaluation
* **`run_forensic_experiment.py`**
    * **Purpose:** The core training script for the *Curated-Wild* dataset.
    * **Function:** Trains the MobileNetV3 encoder using the **Compression-Resistant (CR) Loss**. Implements the Curriculum Learning schedule (Warm-up $\to$ Linear Expansion $\to$ Hard Mining).
    * **Output:** Saves the best model checkpoint (`forensic_model_v1.pth`) and logs validation accuracy.

* **`run_cifake_experiment.py`**
    * **Purpose:** Reproduces the **Baseline** results (Section 4.2).
    * **Function:** Trains and evaluates the model on the CIFAKE dataset (Real vs. Stable Diffusion v1.4) to establish a performance baseline on standard benchmarks.

### 2. Robustness & Ablation Studies
* **`run_platform_simulation.py`**
    * **Purpose:** Conducts the **Robustness Analysis** (Section 5.3).
    * **Function:** Simulates real-world social media pipelines (WhatsApp, Facebook) by applying sequential degradations:
        * Downscaling (Lanczos resampling to 1080px/1600px).
        * Color Space Conversion (sRGB).
        * Aggressive JPEG Re-encoding (QF 70-75).
    * **Output:** Generates the accuracy metrics reported in **Table 5**.

* **`run_robustness_ablation.py`**
    * **Purpose:** Conducts the **Ablation Study** (Section 5.4).
    * **Function:** Trains three separate model variants to validate the CR-Loss:
        1.  Cross-Entropy (CE) Only.
        2.  CE + Naive L2 Consistency.
        3.  CE + **CR-Loss** (Ours).
    * **Output:** Compares the "$\Delta$ Drop" in accuracy at **JPEG QF=50**, producing the data for **Table 6**.

### 3. Generalization (Unseen Models)
* **`run_unseen_eval.py`**
    * **Purpose:** Evaluates **Zero-Shot Generalization** (Section 5.5).
    * **Function:** Runs inference on unseen architectures not present in the training set:
        * **Google Imagen 3** ($N \approx 950$)
        * **Stable Diffusion v1.4** ($N=1,000$)
    * **Output:** Generates the confusion distribution stats (e.g., the 0.0% SDXL misclassification rate for Imagen 3) for **Table 7**.

### 4. Utilities & Visualization
* **`Simulated_Spectral_Fingerprints.py`**
    * **Purpose:** Visualization for **Section 3.2**.
    * **Function:** Generates the **Power Spectral Density (PSD)** plots. It simulates the theoretical spectral artifacts created by upsampling layers (e.g., Stride-2 vs. Stride-4 convolutions) to create **Figure 1**.

* **`evaluate_results.py`**
    * **Purpose:** Final scoring and metric calculation.
    * **Function:** Loads a pre-trained model and calculates Precision, Recall, F1-Score, and the Confusion Matrix on the test set. Ensures consistent reporting of metrics across all experiments.

---

## 🚀 Getting Started

### Prerequisites
* Python 3.8+
* PyTorch 1.12+
* `torchvision`, `numpy`, `pandas`, `Pillow`, `scikit-learn`

### Installation
```bash
pip install torch torchvision pandas numpy pillow scikit-learn matplotlib