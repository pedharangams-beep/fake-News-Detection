import streamlit as st
import pickle

# Load model
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

st.title("📰 Fake News Detection App")

news = st.text_area("Enter News Text:")

if st.button("Predict"):
    if news.strip() == "":
        st.warning("Please enter some text")
    else:
        transformed = vectorizer.transform([news])
        prediction = model.predict(transformed)

        if prediction[0] == 0:
            st.error("🟥 Fake News")
        else:
            st.success("🟩 Real News")