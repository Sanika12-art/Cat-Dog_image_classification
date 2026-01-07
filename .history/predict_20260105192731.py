import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("cat_dog_model.h5")

# CHANGE ONLY THIS LINE WHEN NEEDED
IMAGE_NAME = "test2.jpg"   # use test2.jpg for dog

img = image.load_img(IMAGE_NAME, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

print("Raw prediction value:", prediction[0][0])
