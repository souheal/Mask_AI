import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

# ✅ عدّل هذا المسار حسب مكان الداتا عندك
DATASET_DIR = Path("C:/Users/Owner/Desktop/NN_M/data")  # مثال: Path(r"C:\Users\Gassan\Downloads\face-mask-dataset\dataset")

WITH_MASK_DIR = DATASET_DIR / "with_mask"
WITHOUT_MASK_DIR = DATASET_DIR / "without_mask"

def list_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [p for p in folder.rglob("*") if p.suffix.lower() in exts]

# 1) Count images
with_mask_images = list_images(WITH_MASK_DIR)
without_mask_images = list_images(WITHOUT_MASK_DIR)

n_with = len(with_mask_images)
n_without = len(without_mask_images)
total = n_with + n_without

print("===== Dataset Summary =====")
print(f"With Mask     : {n_with}")
print(f"Without Mask  : {n_without}")
print(f"Total         : {total}")

# 2) Sample image shape + mode
sample_path = random.choice(with_mask_images + without_mask_images)
img = Image.open(sample_path)
print("\n===== Sample Image Info =====")
print(f"Sample path   : {sample_path}")
print(f"Mode          : {img.mode}")  # RGB / L ...
print(f"Size (W,H)    : {img.size}")  # (width, height)

# 3) Show 5 random images from each class
def show_random_images(img_paths, title, n=5):
    chosen = random.sample(img_paths, min(n, len(img_paths)))
    plt.figure(figsize=(12, 3))
    plt.suptitle(title)
    for i, p in enumerate(chosen, 1):
        im = Image.open(p)
        plt.subplot(1, len(chosen), i)
        plt.imshow(im)
        plt.axis("off")
    plt.show()

show_random_images(with_mask_images, "Random Samples - WITH MASK", n=5)
show_random_images(without_mask_images, "Random Samples - WITHOUT MASK", n=5)

# 4) Bar chart class distribution
plt.figure(figsize=(6, 4))
classes = ["with_mask", "without_mask"]
counts = [n_with, n_without]
plt.bar(classes, counts)
plt.title("Class Distribution")
plt.ylabel("Number of Images")
plt.show()