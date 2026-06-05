import streamlit as st

# MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Mental Health Question Classifier",
    page_icon="🧠",
    layout="centered"
)

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================
# CONFIG
# ==========================

MODEL_PATH = "model/mhqa_deberta_v3"

id2label = {
    0: "Diagnostic",
    1: "Factoid",
    2: "Preventive",
    3: "Prognostic"
}

# ==========================
# LOAD MODEL
# ==========================

@st.cache_resource
def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        "microsoft/deberta-v3-base",
        use_fast=False
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    model.eval()

    return tokenizer, model


tokenizer, model = load_model()

# ==========================
# PREDICTION
# ==========================

def predict_question(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():

        outputs = model(**inputs)

        probs = torch.softmax(
            outputs.logits,
            dim=1
        )

        pred_id = torch.argmax(
            probs,
            dim=1
        ).item()

        confidence = probs[0][pred_id].item()

    return id2label[pred_id], confidence


# ==========================
# UI
# ==========================

st.title("🧠 Mental Health Question Type Classification")

st.write(
    """
    Predict the category of a mental health question.

    Classes:
    - Diagnostic
    - Factoid
    - Preventive
    - Prognostic
    """
)

question = st.text_area(
    "Enter a Question",
    height=150
)

if st.button("Predict"):

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        label, confidence = predict_question(
            question
        )

        st.success(
            f"Predicted Class: {label}"
        )

        st.info(
            f"Confidence Score: {confidence:.2%}"
        )