import streamlit as st
import pickle

# Load trained model
with open("fake_news_model.pkl", "rb") as file:
    model = pickle.load(file)

# Page settings
st.set_page_config(
    page_title="AI Fake News Detector",
    page_icon="📰",
    layout="centered"
)

st.title("📰 AI Fake News Detector")
st.write("Enter a news headline or article below to check whether it is likely TRUE or FAKE.")

# Input
news_text = st.text_area(
    "Enter News:",
    height=200,
    placeholder="Paste a news headline or article here..."
)

# Check button
if st.button("🔍 Check News", use_container_width=True):

    if news_text.strip() == "":
        st.warning("Please enter some news first.")

    else:
        prediction = model.predict([news_text])[0]
        probabilities = model.predict_proba([news_text])[0]

        confidence = max(probabilities) * 100

        if prediction == 1:
            st.success("✅ TRUE")
            st.write(f"Model confidence: **{confidence:.2f}%**")

        else:
            st.error("❌ FAKE")
            st.write(f"Model confidence: **{confidence:.2f}%**")