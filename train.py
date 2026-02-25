import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.metrics import Precision, Recall

# ===== Load CSV splits =====
train_df = pd.read_csv("train_split.csv")
val_df = pd.read_csv("val_split.csv")
test_df = pd.read_csv("test_split.csv")

# labels strings for binary mode
train_df["label"] = train_df["label"].astype(str)
val_df["label"]   = val_df["label"].astype(str)
test_df["label"]  = test_df["label"].astype(str)

IMG_SIZE = 224
BATCH_SIZE = 32
classes_order = ["0", "1"]

# ===== Generators =====
train_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)
val_test_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
)

train_gen = train_datagen.flow_from_dataframe(
    train_df, x_col="path", y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=classes_order,
    shuffle=True
)

val_gen = val_test_datagen.flow_from_dataframe(
    val_df, x_col="path", y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=classes_order,
    shuffle=False
)

# ===== Build Model =====
base_model = MobileNetV2(weights="imagenet", include_top=False,
                         input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False  # Stage 1 freeze

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid")
])

# ===== Callbacks =====
callbacks = [
    ModelCheckpoint("best_model.keras", monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)
]

# ===== Stage 1 Training (head only) =====
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", Precision(name="precision"), Recall(name="recall")]
)

print("\n===== Stage 1: Training classifier head (base frozen) =====")
hist1 = model.fit(train_gen, validation_data=val_gen, epochs=5, callbacks=callbacks)

# ===== Stage 2 Fine-tuning (unfreeze last layers) =====
base_model.trainable = True

# unfreeze last 30 layers فقط (سريع على CPU)
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy", Precision(name="precision"), Recall(name="recall")]
)

print("\n===== Stage 2: Fine-tuning (last 30 layers unfrozen) =====")
hist2 = model.fit(train_gen, validation_data=val_gen, epochs=5, callbacks=callbacks)

# ===== Plot curves =====
def plot_history(h1, h2, metric):
    m1 = h1.history[metric]
    m2 = h2.history[metric]
    v1 = h1.history["val_" + metric]
    v2 = h2.history["val_" + metric]

    plt.figure()
    plt.plot(range(1, len(m1)+1), m1, label=f"train (stage1)")
    plt.plot(range(1, len(v1)+1), v1, label=f"val (stage1)")
    plt.plot(range(len(m1)+1, len(m1)+len(m2)+1), m2, label=f"train (stage2)")
    plt.plot(range(len(v1)+1, len(v1)+len(v2)+1), v2, label=f"val (stage2)")
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(f"{metric} vs Epoch")
    plt.legend()
    plt.show()

plot_history(hist1, hist2, "loss")
plot_history(hist1, hist2, "accuracy")