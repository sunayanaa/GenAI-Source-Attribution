#Simulated_Spectral_Fingerprints.py
#ver 1.0
# used to generate Fig. 1 Conceptual illustration of frequency domain fingerprints. 
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import convolve

def generate_pink_noise(shape):
    """Generates 1/f spatial noise to mimic natural image statistics."""
    noise = np.random.randn(*shape)
    r = np.fft.fftfreq(shape[0])[:, None] ** 2 + np.fft.fftfreq(shape[1])[None, :] ** 2
    r[0, 0] = 1  # Avoid division by zero
    spectrum = np.fft.fft2(noise) / np.sqrt(r)
    return np.real(np.fft.ifft2(spectrum))

def get_psd(image):
    """Computes the Log Power Spectral Density."""
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
    return magnitude_spectrum

# 1. Base Latent (1/f Natural Statistics)
size = 256
latent = generate_pink_noise((64, 64)) # Start small, will upsample

# 2. Simulate "Stable Diffusion" (Bilinear Upsampling)
# Bilinear interpolation acts as a low-pass filter, suppressing high freq
import cv2
sd_fake = cv2.resize(latent, (size, size), interpolation=cv2.INTER_LINEAR)

# 3. Simulate "Midjourney / GAN" (Transposed Conv / Zero Insertion)
# Zero insertion creates strong spectral replicas (checkerboard artifacts)
mj_fake = np.zeros((size, size))
stride = 4
# Insert values at stride (Upsampling by inserting zeros)
mj_fake[::stride, ::stride] = latent
# Convolve with a simple kernel (mimicking the decoder weights)
kernel = np.ones((4, 4))
mj_fake = convolve(mj_fake, kernel)

# 4. Simulate "Model C" (Different Stride/Kernel)
# Stride 2 (common in ProGAN/StyleGAN)
gan_fake = np.zeros((size, size))
stride_2 = 2
latent_128 = cv2.resize(latent, (128, 128)) # Intermediate size
gan_fake[::stride_2, ::stride_2] = latent_128
kernel_2 = np.ones((3, 3))
gan_fake = convolve(gan_fake, kernel_2)


# --- Plotting ---
fig, axes = plt.subplots(1, 4, figsize=(20, 5))

titles = [
    "Natural Image Proxy\n(1/f Statistics)", 
    "Stable Diffusion\n(Bilinear Upsample)", 
    "Midjourney\n(Transposed Conv Stride=4)", 
    "Legacy GAN\n(Transposed Conv Stride=2)"
]

images = [
    cv2.resize(latent, (size, size)), # Just resized for viewing
    sd_fake, 
    mj_fake, 
    gan_fake
]

for i, ax in enumerate(axes):
    # Compute FFT of the final generated image
    psd = get_psd(images[i])
    
    # Plot heatmap
    im = ax.imshow(psd, cmap='inferno')
    ax.set_title(titles[i], fontsize=12)
    ax.axis('off')
    
    # Add annotations for the peaks
    if i == 2: # Midjourney
        ax.text(10, 20, "Strong Replicas", color='cyan', fontsize=10, weight='bold')
    if i == 1: # SD
        ax.text(10, 20, "Freq Suppression", color='white', fontsize=10, weight='bold')

plt.suptitle("Simulated Spectral Fingerprints of Different Generative Upsamplers (Log PSD)\n", fontsize=16)
plt.tight_layout()
plt.show()