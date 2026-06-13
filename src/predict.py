import pickle

# Load model
with open("../model/model.pkl", "rb") as f:
    vectorizer, model = pickle.load(f)

def predict_spam(text):
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    return "Spam" if prediction == 1 else "Not Spam"

# Test
if __name__ == "__main__":
    msg = input("Enter message: ")
    print(predict_spam(msg))