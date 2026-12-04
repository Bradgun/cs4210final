import streamlit as st
import joblib

# Load the trained model and vectorizer
model = joblib.load("email_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("Phishing Detector")

st.write("Enter an email for analysis, and the model will determine if it's safe or a phishing attempt. Please note that this is only a prediction model and it could make mistakes. Be weary of emails that ask for personal information, even if the model predicts it as safe.")

email_text = st.text_area("Email Text", height=200)


if st.button("Check Email"):
    if email_text.strip():
        email_features = vectorizer.transform([email_text])
        prediction = model.predict(email_features)[0]

        if prediction == "Phishing Email":
            st.error("This email may be a phishing attempt.")
        else:
            st.success("This email appears to be legitimate.")
    else:
        st.warning("Please enter an email first.")
