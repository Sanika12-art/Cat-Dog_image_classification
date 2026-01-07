import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("cat_dog_model.h5")

# IMPORTANT: class order from training
CLASS_NAMES = ["cat", "dog"]  # must match training output

# CHANGE ONLY THIS IMAGE PATH
img_path = r"C:\Users\SANIKA\Desktop\cat_dog_project\test2.jpg"

# Safety check
print("Using image:", img_path)
print("File exists:", os.path.exists(img_path))

# Load & preprocess image
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)[0][0]
print("Raw prediction value:", prediction)

# Correct decision logic
if prediction < 0.5:
    print("Prediction:", CLASS_NAMES[0])  # cat
else:
    print("Prediction:", CLASS_NAMES[1])  # dog
