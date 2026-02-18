import streamlit as st
import pickle

st.set_page_config(page_title="Spam Message Classifier")

with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

st.title("📩 Spam Message Classifier")
st.write("Enter a message to check whether it is Spam or Not Spam")

message = st.text_area("Message")

if st.button("Check Message"):
    if message.strip() == "":
        st.warning("Please enter a message")
    else:
        vector = vectorizer.transform([message])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.error("🚨 This message is SPAM")
        else:
            st.success("✅ This message is NOT SPAM")
