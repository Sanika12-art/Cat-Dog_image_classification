import tensorflow as tf
import numpy as np
import os
from tensorflow.keras.preprocessing import image

# Load trained model
model = tf.keras.models.load_model("cat_dog_model.h5")

# 👇 CHANGE ONLY THIS LINE TO TEST DIFFERENT IMAGES
img_path = "C:\\Users\\SANIKA\\Desktop\\cat_dog_project\\test2.jpg"


  # or "test.jpg"

print("Using image:", img_path)
print("File exists:", os.path.exists(img_path))

# Load and preprocess image
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)[0][0]
print("Raw prediction value:", prediction)

# Interpret result
if prediction < 0.3:
    print("Prediction: Cat (confident)")
elif prediction > 0.7:
    print("Prediction: Dog (confident)")
else:
    print("Prediction: Not sure (need better training)")
