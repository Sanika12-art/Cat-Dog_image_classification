import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image 
import os

model = tf.keras.models.load_model("cat_dog_model.h5")

img_path = "test2.jpg"


  # CHANGE ONLY THIS LINE

img = image.load_img(img_path, target_size=(128,128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)[0][0]

print("Raw prediction value:", prediction)

if prediction < 0.3:
    print("Prediction: Cat (confident)")
elif prediction > 0.7:
    print("Prediction: Dog (confident)")
else:
    print("Prediction: Not sure (need better training)")

print("Using image:", img_path)
print("File exists:", os.path.exists(img_path))
