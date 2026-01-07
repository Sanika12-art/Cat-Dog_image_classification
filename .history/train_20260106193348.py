import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 20

train_data = image_dataset_from_directory(
    "data/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

# ✅ ADD THIS LINE
print("Class order:", train_data.class_names)

train_data = train_data.map(lambda x, y: (x / 255.0, y))

from model import model

model.fit(train_data, epochs=EPOCHS)

model.save("cat_dog_model.h5")
print("Model retrained and saved")
print("Class order:", train_data.class_names)
