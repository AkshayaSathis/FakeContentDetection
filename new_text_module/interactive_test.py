import pickle
from preprocess import clean_text

model = pickle.load(open("text_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

print("Text Fake/Real Detector")
print("Type 'exit' to stop\n")

while True:
    user_input = input("Enter text: ")

    if user_input.lower() == "exit":
        print("Exiting...")
        break

    cleaned = clean_text(user_input)
    vec = vectorizer.transform([cleaned])
    pred = model.predict(vec)[0]

    result = "REAL" if pred == 1 else "FAKE"
    print("Prediction:", result, "\n")
