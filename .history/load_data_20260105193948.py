import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

train_data = image_dataset_from_directory(
    "data/train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary"
)

# ✅ PRINT CLASS NAMES HERE
print("Class names:", train_data.class_names)

# THEN normalize
train_data = train_data.map(lambda x, y: (x / 255.0, y))

print("Data pipeline created successfully")
