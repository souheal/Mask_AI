import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from tensorflow.keras.preprocessing.image import ImageDataGenerator

test_df = pd.read_csv("test_split.csv")
test_df["label"] = test_df["label"].astype(str)

IMG_SIZE = 224
BATCH_SIZE = 32
classes_order = ["0", "1"]

test_datagen = ImageDataGenerator(
    preprocessing_function=tf.keras.applications.mobilenet_v2.preprocess_input
)

test_gen = test_datagen.flow_from_dataframe(
    test_df,
    x_col="path",
    y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    classes=classes_order,
    shuffle=False
)

model = tf.keras.models.load_model("best_model.keras")

# evaluate
loss, acc, prec, rec = model.evaluate(test_gen, verbose=0)
print("===== Test Results =====")
print(f"Test Loss      : {loss:.4f}")
print(f"Test Accuracy  : {acc:.4f}")
print(f"Test Precision : {prec:.4f}")
print(f"Test Recall    : {rec:.4f}")

# predictions
y_true = test_gen.classes
y_prob = model.predict(test_gen, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

# confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:\n", cm)

plt.figure(figsize=(5,4))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xticks([0,1], ["No Mask (0)", "Mask (1)"])
plt.yticks([0,1], ["No Mask (0)", "Mask (1)"])
plt.xlabel("Predicted")
plt.ylabel("True")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.colorbar()
plt.show()

# report (precision/recall/f1)
print("\n===== Classification Report =====")
print(classification_report(y_true, y_pred, target_names=["No Mask (0)", "Mask (1)"]))

# ROC
fpr, tpr, _ = roc_curve(y_true, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()