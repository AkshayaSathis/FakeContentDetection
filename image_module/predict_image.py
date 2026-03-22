import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model("image_module/best_model.keras")
# Class names (VERY IMPORTANT – from training output)
class_names = ['fake', 'real']

# Ask user for image path
img_path = input("Enter the path of the image to test: ")

# Load image
img = image.load_img(img_path, target_size=(224, 224))

# Convert to array
img_array = image.img_to_array(img)

# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)

# Normalize (IMPORTANT – must match training rescaling 1./255)
img_array = img_array / 255.0

prediction = model.predict(img_array)

print("Raw prediction:", prediction)

predicted_class_index = prediction.argmax()

class_names = ['fake', 'real']

predicted_label = class_names[predicted_class_index]

confidence = prediction[0][predicted_class_index] * 100

print("\n🔍 RESULT")
print("------------------")
print("Prediction :", predicted_label.upper())
print(f"Confidence : {confidence:.2f}%")
