import os
import cv2
import numpy as np

print("Preprocessing script started...")  # should print immediately

# Path to dataset folder
DATASET_PATH = os.path.join(os.getcwd(), "dataset")
IMG_SIZE = 224

print(f"Dataset folder path: {DATASET_PATH}")

def load_images(folder_name, label):
    images = []
    labels = []

    folder_path = os.path.join(DATASET_PATH, folder_name)
    print(f"Looking for images in: {folder_path}")  # debug

    if not os.path.exists(folder_path):
        print(f"Folder does not exist: {folder_path}")
        return images, labels

    for file_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, file_name)
        print(f"Trying to read: {img_path}")  # debug

        img = cv2.imread(img_path)
        if img is None:
            print(f"Failed to read: {img_path}")  # debug
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0

        images.append(img)
        labels.append(label)

    return images, labels

# Load real and fake images
real_images, real_labels = load_images("real", 0)
fake_images, fake_labels = load_images("fake", 1)

print("Real images loaded:", len(real_images))
print("Fake images loaded:", len(fake_images))

X = np.array(real_images + fake_images)
y = np.array(real_labels + fake_labels)

if len(X) > 0:
    print("Total images loaded:", len(X))
    print("Image shape:", X.shape)
    print("Labels shape:", y.shape)
else:
    print("No images loaded. Check folder names and image files.")
