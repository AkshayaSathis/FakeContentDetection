import streamlit as st
import numpy as np
import cv2
import pickle

from new_text_module.preprocess import clean_text

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Fake Content Detection", layout="wide")
st.title("🛡️ Fake Content Detection Web App")

# -----------------------------
# Cached model loaders — loaded once, reused on every rerun
# -----------------------------
@st.cache_resource
def load_text_models():
    text_model = pickle.load(open("new_text_module/text_model.pkl", "rb"))
    text_vectorizer = pickle.load(open("new_text_module/vectorizer.pkl", "rb"))
    return text_model, text_vectorizer

@st.cache_resource
def load_image_model():
    from tensorflow.keras.models import load_model
    return load_model("image_module/best_model.keras")

# -----------------------------
# Mode Selection
# -----------------------------
mode = st.radio(
    "Choose Detection Module",
    ["Text Detection", "Image Detection"]
)

# =============================
# TEXT MODULE
# =============================
if mode == "Text Detection":

    st.subheader("📝 Text Fake Detection")

    text_model, text_vectorizer = load_text_models()

    user_text = st.text_area("Enter text to check")

    if st.button("Predict Text"):

        user_text = user_text.strip().lower()
        opinion_phrases = ["i think", "i believe", "i feel", "in my opinion"]

        # -----------------------------
        # INPUT VALIDATION
        # -----------------------------
        if not user_text:
            st.warning("Please enter a statement.")

        elif len(user_text.split()) < 3:
            st.warning("Please enter a meaningful factual statement (minimum 3 words).")

        elif any(phrase in user_text for phrase in opinion_phrases):
            st.warning("Opinion-based statements are not allowed. Please enter a factual statement.")

        # -----------------------------
        # RULE-BASED KNOWLEDGE CHECKS
        # -----------------------------

        # Orbit / revolution direction
        elif any(w in user_text for w in ["revolves", "orbits", "revolve", "orbit"]) and \
             any(w in user_text for w in ["sun", "earth", "moon"]):

            sun_around_earth = (
                ("sun" in user_text or "solar" in user_text) and
                ("around the earth" in user_text or "around earth" in user_text or
                 "orbits the earth" in user_text or "orbits earth" in user_text or
                 "around our earth" in user_text)
            )
            earth_around_sun = (
                ("earth" in user_text) and
                ("around the sun" in user_text or "around sun" in user_text or
                 "orbits the sun" in user_text or "orbits sun" in user_text)
            )
            moon_around_earth = (
                ("moon" in user_text) and
                ("around the earth" in user_text or "around earth" in user_text or
                 "orbits the earth" in user_text or "orbits earth" in user_text)
            )
            moon_around_sun = (
                ("moon" in user_text) and
                ("around the sun" in user_text or "around sun" in user_text or
                 "orbits the sun" in user_text or "orbits sun" in user_text)
            )

            if sun_around_earth or moon_around_sun:
                st.error("Prediction: FAKE (Knowledge Rule)")
            elif earth_around_sun or moon_around_earth:
                st.success("Prediction: REAL (Knowledge Rule)")
            else:
                cleaned_text = clean_text(user_text)
                text_vec = text_vectorizer.transform([cleaned_text])
                pred = text_model.predict(text_vec)[0]
                prediction = "REAL" if pred == 1 else "FAKE"
                if prediction == "REAL":
                    st.success(f"Prediction: {prediction}")
                else:
                    st.error(f"Prediction: {prediction}")

            st.stop()

        # Sunrise direction
        elif "sunrise" in user_text or "sun rises" in user_text or "sun rise" in user_text:

            if "east" in user_text:
                st.success("Prediction: REAL (Knowledge Rule)")

            elif "west" in user_text or "north" in user_text or "south" in user_text:
                st.error("Prediction: FAKE (Knowledge Rule)")

            else:
                st.warning("Incomplete sunrise statement.")

            st.stop()

        # -----------------------------
        # ML MODEL PREDICTION
        # -----------------------------
        else:
            cleaned_text = clean_text(user_text)
            text_vec = text_vectorizer.transform([cleaned_text])

            pred = text_model.predict(text_vec)[0]
            prediction = "REAL" if pred == 1 else "FAKE"

            if prediction == "REAL":
                st.success(f"Prediction: {prediction}")
            else:
                st.error(f"Prediction: {prediction}")

# =============================
# IMAGE MODULE
# =============================
elif mode == "Image Detection":
    st.subheader("🖼️ Image Fake Detection")

    try:
        image_model = load_image_model()

        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:
            file_bytes = np.frombuffer(uploaded_file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img, (224, 224))
            img_input = np.expand_dims(img_resized.astype(np.float32), axis=0)

            pred = image_model.predict(img_input)

            fake_prob = pred[0][0]
            real_prob = pred[0][1]

            if real_prob > fake_prob:
                prediction = "REAL"
                confidence = real_prob
            else:
                prediction = "FAKE"
                confidence = fake_prob

            st.image(img_resized, channels="RGB", width=300)

            if prediction == "REAL":
                st.success(f"Prediction: {prediction} ({confidence*100:.2f}% confidence)")
            else:
                st.error(f"Prediction: {prediction} ({confidence*100:.2f}% confidence)")

    except Exception as e:
        st.error("Image module failed to load.")
        st.text(str(e))
