import os

cat_dir = "data/train/cat"
dog_dir = "data/train/dog"

print("Number of cat images:", len(os.listdir(cat_dir)))
print("Number of dog images:", len(os.listdir(dog_dir)))

print("\nSample cat images:", os.listdir(cat_dir)[:5])
print("Sample dog images:", os.listdir(dog_dir)[:5])
