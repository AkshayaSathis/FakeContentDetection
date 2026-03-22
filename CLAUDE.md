# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the Application

```bash
# Launch the Streamlit web app
streamlit run app.py

# Train the image classification model
python image_module/train_model.py

# Train the text classification model
python new_text_module/train_text_model.py

# Test image prediction standalone
python image_module/predict_image.py

# Interactive text prediction CLI
python new_text_module/interactive_test.py
```

## Dependencies

There is no `requirements.txt`. Key dependencies:
- `streamlit` — web UI
- `tensorflow` / `keras` — image model (MobileNetV2)
- `scikit-learn` — text model (LinearSVC + TfidfVectorizer)
- `opencv-python` (`cv2`) — image loading and preprocessing
- `numpy`, `pandas`

## Architecture

This is a dual-module fake content detection system exposed via a Streamlit UI.

### Text Detection (`new_text_module/`)

Pipeline: user text → `clean_text()` (preprocess.py) → TF-IDF vectorization (`vectorizer.pkl`) → LinearSVC (`text_model.pkl`) → REAL/FAKE label.

- `max_features=5000`, `ngram_range=(1,2)` for TF-IDF
- Rule-based pre-filters in `app.py` reject short input (<3 words), opinion phrases ("I think", "I believe"), and apply a sunrise geographic rule (East → REAL, others → FAKE)
- Labels: `1 = REAL`, `0 = FAKE`
- Training data: `new_text_module/data/simple_text_dataset.csv`

### Image Detection (`image_module/`)

Pipeline: uploaded image → OpenCV decode → BGR→RGB → resize 224×224 → normalize [0,1] → MobileNetV2 transfer learning model → softmax [P(fake), P(real)].

- Base: MobileNetV2 pretrained on ImageNet, frozen weights
- Custom head: GlobalAveragePooling2D → Dense(128, relu) → Dropout(0.5) → Dense(2, softmax)
- **Class order is `['fake', 'real']`** — index 0 = fake, index 1 = real
- Active model loaded in `app.py`: `image_module/fake_real_model.h5`
- Training uses folder-based dataset: `image_module/dataset/train/{fake,real}/` and `image_module/dataset/valid/{fake,real}/`
- Training config: batch=32, epochs=20, Adam optimizer, EarlyStopping + ModelCheckpoint callbacks

### Entry Point (`app.py`)

Streamlit UI with a radio button to switch between Text and Image modes. Each mode loads its respective saved model/vectorizer at prediction time and displays the result with a confidence percentage.

## Key Files

| File | Purpose |
|------|---------|
| `app.py` | Main Streamlit application (UI + inference logic) |
| `image_module/fake_real_model.h5` | Active image model used by app.py |
| `image_module/train_model.py` | Image model training script |
| `new_text_module/text_model.pkl` | Trained LinearSVC classifier |
| `new_text_module/vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `new_text_module/preprocess.py` | `clean_text()` utility (lowercase, strip non-alpha) |
| `new_text_module/train_text_model.py` | Text model training script |
