import pickle
from preprocess import clean_text

# Load model and vectorizer
model = pickle.load(open("text_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def predict(text):
    text = clean_text(text)
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    return "REAL" if pred == 1 else "FAKE"

# Test sentences
tests = [
    "India won the cricket match today",
    "Vaccines cause autism",
    "The earth revolves around the sun",
    "Aliens control the government"
]

for t in tests:
    print(t, "->", predict(t))
