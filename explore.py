import os
import random
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ✅ عدّل المسار حسب جهازك
DATASET_DIR = Path(r"C:\Users\Owner\Desktop\NN_M\data")

WITH_MASK_DIR = DATASET_DIR / "with_mask"
WITHOUT_MASK_DIR = DATASET_DIR / "without_mask"

def list_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [p for p in folder.rglob("*") if p.suffix.lower() in exts]

# 1) Build dataframe (paths + labels)
with_mask_images = list_images(WITH_MASK_DIR)
without_mask_images = list_images(WITHOUT_MASK_DIR)

data = []
for p in with_mask_images:
    data.append((str(p), 1))  # 1 = with_mask
for p in without_mask_images:
    data.append((str(p), 0))  # 0 = without_mask

df = pd.DataFrame(data, columns=["path", "label"])

print("Total samples:", len(df))
print(df["label"].value_counts())

# 2) Split 70/15/15 stratified
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,          # 30% goes to val+test
    random_state=42,
    stratify=df["label"]
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,          # split 30% into 15% val and 15% test
    random_state=42,
    stratify=temp_df["label"]
)

print("\n===== Split Sizes =====")
print("Train:", len(train_df))
print("Val  :", len(val_df))
print("Test :", len(test_df))

def split_stats(name, dframe):
    counts = dframe["label"].value_counts().to_dict()
    with_mask = counts.get(1, 0)
    without_mask = counts.get(0, 0)
    print(f"{name:5s} -> with_mask: {with_mask}, without_mask: {without_mask}, total: {len(dframe)}")

print("\n===== Split Class Distribution =====")
split_stats("Train", train_df)
split_stats("Val", val_df)
split_stats("Test", test_df)

# 3) Pie chart for split ratios
sizes = [len(train_df), len(val_df), len(test_df)]
labels = ["Train (70%)", "Val (15%)", "Test (15%)"]

plt.figure(figsize=(6,6))
plt.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=90)
plt.title("Dataset Split Ratios")
plt.show()

# 4) Bar chart (counts per split)
plt.figure(figsize=(7,4))
plt.bar(["Train", "Val", "Test"], sizes)
plt.title("Number of Samples per Split")
plt.ylabel("Count")
plt.show()

# 5) Save splits to CSV (very useful later)
train_df.to_csv("train_split.csv", index=False)
val_df.to_csv("val_split.csv", index=False)
test_df.to_csv("test_split.csv", index=False)

print("\n✅ Saved: train_split.csv, val_split.csv, test_split.csv")