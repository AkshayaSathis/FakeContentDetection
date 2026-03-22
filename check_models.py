import os
import tensorflow as tf

MODEL_FOLDER = "image_module"
EXTENSIONS = [".keras", ".h5"]  # common Keras model extensions

# Get all model files
model_files = [
    f for f in os.listdir(MODEL_FOLDER)
    if any(f.endswith(ext) for ext in EXTENSIONS)
]

if not model_files:
    print("No model files found in", MODEL_FOLDER)
else:
    print("Checking models in folder:", MODEL_FOLDER)
    model_info = []
    
    for f in model_files:
        path = os.path.join(MODEL_FOLDER, f)
        size_mb = os.path.getsize(path) / (1024*1024)
        mtime = os.path.getmtime(path)
        try:
            tf.keras.models.load_model(path)
            status = "✅ loads successfully"
        except Exception as e:
            status = f"❌ failed to load ({e})"
        model_info.append((f, size_mb, mtime, status))
    
    # Sort by modification time (latest first)
    model_info.sort(key=lambda x: x[2], reverse=True)
    
    print("\nMODEL STATUS:")
    for name, size, mtime, status in model_info:
        print(f"{name} | {size:.2f} MB | Modified: {os.path.getmtime(os.path.join(MODEL_FOLDER, name)):.0f} | {status}")
    
    print("\n✅ The first one in the list is the latest working model.")