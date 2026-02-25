import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image

IMG_SIZE = 224

model = tf.keras.models.load_model("best_model.keras")

img_path = "real_test2.jpg"
img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
img_array = image.img_to_array(img)
img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)[0][0]

label = "Mask (1)" if prediction >= 0.5 else "No Mask (0)"
confidence = prediction if prediction >= 0.5 else 1 - prediction

plt.imshow(img)
plt.title(f"Prediction: {label}\nConfidence: {confidence:.4f}")
plt.axis("off")
plt.show()