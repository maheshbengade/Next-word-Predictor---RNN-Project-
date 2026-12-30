import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

# Load tokenizer
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load trained model
model = load_model("next_word_model.h5")

# Max length (same as training)
max_len = 4   # change if your training max_len is different

# Function to predict next word
def predict_next_word(seed_text):
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    token_list = pad_sequences([token_list], maxlen=max_len-1, padding='pre')

    predicted = np.argmax(model.predict(token_list), axis=-1)

    for word, index in tokenizer.word_index.items():
        if index == predicted:
            return word

# Streamlit UI
st.title("🧠 Next Word Predictor (RNN)")
st.write("Type a sentence and get next word prediction")

input_text = st.text_input("Enter your text:")

if st.button("Predict"):
    if input_text.strip() == "":
        st.warning("Please enter some text")
    else:
        next_word = predict_next_word(input_text)
        st.success(f"Next word: **{next_word}**")