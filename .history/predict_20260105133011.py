import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("cat_dog_model.h5")

img = image.load_img("test2.jpg", target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

confidence = prediction[0][0]

print("Raw prediction value:", confidence)

if confidence > 0.5:
    print(f"Prediction: DOG 🐶 (confidence: {confidence:.2f})")
else:
    print(f"Prediction: CAT 🐱 (confidence: {1-confidence:.2f})")
