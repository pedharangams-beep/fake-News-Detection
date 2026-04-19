import pickle

# Load model and vectorizer
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

while True:
    news = input("\nEnter news (or type 'exit'): ")

    if news.lower() == "exit":
        break

    transformed = vectorizer.transform([news])
    prediction = model.predict(transformed)

    if prediction[0] == 0:
        print("🟥 Fake News")
    else:
        print("🟩 Real News")