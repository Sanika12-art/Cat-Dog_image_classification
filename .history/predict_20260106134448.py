import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("cat_dog_model.h5")

img_path = r"C:\Users\SANIKA\Desktop\cat_dog_project\test2.jpg"  # change image here only

img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)[0][0]

print("Raw prediction value:", prediction)

if prediction < 0.5:
    print("Prediction: CAT")
else:
    print("Prediction: DOG")
