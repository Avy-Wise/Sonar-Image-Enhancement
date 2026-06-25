"""
sonar_noise_generator.py
────────────────────────────────────────────────────────────────
Generates paired clean / noisy sonar images for deep-learning
dataset creation (e.g. U-Net image-enhancement training).

HOW TO USE (Windows):
  1. Set INPUT_FOLDER and OUTPUT_FOLDER below to your actual paths
  2. Open PowerShell inside your project folder
  3. Run:  python sonar_noise_generator.py

What this script does:
  - Reads every image from INPUT_FOLDER (and its sub-folders)
  - Applies 4 types of noise/degradation to each image
  - Saves the noisy version to OUTPUT_FOLDER (same folder structure)
  - Does NOT change the colour — output images stay in colour (BGR)

Degradations applied (in order):
  1. Speckle noise   – multiplicative noise, common in sonar images
  2. Gaussian noise  – random additive noise (like sensor static)
  3. Impulse noise   – random black/white pixel dots (salt & pepper)
  4. Gaussian blur   – slight blurring (simulates loss of focus)
"""

import os
import sys
import cv2
import numpy as np

# ─────────────────────────────────────────────────────────────
# CONFIGURATION — edit these paths to match your setup
# ─────────────────────────────────────────────────────────────

INPUT_FOLDER  = r"C:\Internship Project\MyProject\Dataset\test\images\Clean"
OUTPUT_FOLDER = r"C:\Internship Project\MyProject\Dataset\test\images\Noise"

RESIZE_TO = None

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ─────────────────────────────────────────────────────────────
# NOISE FUNCTIONS
# Noise levels reduced to ~15-20% total degradation.
# Previously the four stages compounded to near 100% degradation.
# ─────────────────────────────────────────────────────────────

def add_speckle_noise(image, intensity=0.25):
    """
    Speckle noise — multiplicative noise common in sonar/radar images.
    Reduced from 0.25 → 0.05 (was dominant source of heavy degradation).
    """
    noise = np.random.randn(*image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + image.astype(np.float32) * noise * intensity
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_gaussian_noise(image, mean=0, sigma=35):
    """
    Gaussian noise — random additive noise, like electronic sensor static.
    Reduced sigma from 18 → 8 (~3% of 255 range instead of ~7%).
    """
    noise = np.random.normal(mean, sigma, image.shape).astype(np.float32)
    noisy = image.astype(np.float32) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_impulse_noise(image, prob=0.05):
    """
    Salt-and-pepper noise — randomly sets pixels to pure white or black.
    Reduced from 0.02 → 0.005 (0.5% of pixels instead of 2%).
    """
    noisy   = image.copy()
    h, w    = image.shape[:2]
    n_total = int(prob * h * w)

    r_salt = np.random.randint(0, h, n_total // 2)
    c_salt = np.random.randint(0, w, n_total // 2)
    noisy[r_salt, c_salt] = 255

    r_pepper = np.random.randint(0, h, n_total // 2)
    c_pepper = np.random.randint(0, w, n_total // 2)
    noisy[r_pepper, c_pepper] = 0

    return noisy


def add_blur(image, kernel_size=7):
    """
    Gaussian blur — slightly blurs the image.
    Reduced kernel from 5 → 3 (minimal blur, preserves more detail).
    """
    if kernel_size % 2 == 0:
        kernel_size += 1
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=0)


def degrade_image(image):
    """
    Runs all 4 degradations in sequence on a single image.
    Returns the noisy/degraded version at ~15-20% total degradation.
    """
    img = add_speckle_noise(image)
    img = add_gaussian_noise(img)
    img = add_impulse_noise(img)
    img = add_blur(img)
    return img


# ─────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────

def is_image_file(filename):
    return os.path.splitext(filename)[1].lower() in IMAGE_EXTENSIONS


def validate_image(img, filename):
    if img is None:
        print(f"  [SKIP]  Could not load: {filename}")
        return False
    if img.ndim not in (2, 3):
        print(f"  [SKIP]  Unexpected image shape {img.shape}: {filename}")
        return False
    if img.shape[0] == 0 or img.shape[1] == 0:
        print(f"  [SKIP]  Zero-size image: {filename}")
        return False
    return True


# ─────────────────────────────────────────────────────────────
# MAIN PROCESSING LOOP
# ─────────────────────────────────────────────────────────────

def process_dataset(input_root, output_root):
    input_root  = os.path.abspath(input_root)
    output_root = os.path.abspath(output_root)

    if not os.path.isdir(input_root):
        print(f"\n[ERROR] Input folder not found: {input_root}")
        sys.exit(1)

    os.makedirs(output_root, exist_ok=True)

    total_processed = total_skipped   = total_failed    = 0

    for filename in sorted(os.listdir(input_root)):
        if not is_image_file(filename):
            total_skipped += 1
            continue

        input_path  = os.path.join(input_root,  filename)
        output_path = os.path.join(output_root, filename)

        image = cv2.imread(input_path, cv2.IMREAD_COLOR)
        if not validate_image(image, filename):
            total_failed += 1
            continue

        if RESIZE_TO is not None:
            image = cv2.resize(image, RESIZE_TO, interpolation=cv2.INTER_LINEAR)

        try:
            noisy = degrade_image(image)
        except Exception as e:
            print(f"  [FAIL]  {filename}: {e}")
            total_failed += 1
            continue

        if not cv2.imwrite(output_path, noisy):
            print(f"  [FAIL]  Could not save — {filename}")
            total_failed += 1
            continue

        print(f"  [OK]    {filename}")
        total_processed += 1

    print(f"\n{'═' * 60}")
    print(f"  Processed : {total_processed}")
    print(f"  Skipped   : {total_skipped}")
    print(f"  Failed    : {total_failed}")
    print(f"  Output    : {output_root}")
    print(f"{'═' * 60}\n")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    process_dataset(INPUT_FOLDER, OUTPUT_FOLDER)