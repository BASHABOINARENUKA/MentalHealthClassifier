# Mental Health Question Type Classification using DeBERTa-v3

## Overview

This project classifies mental health-related questions into four categories:

* Diagnostic
* Factoid
* Preventive
* Prognostic

The model is built using Microsoft's DeBERTa-v3-base transformer and fine-tuned on a Mental Health Question Answering (MHQA) dataset containing more than 56,000 questions.

---

## Problem Statement

Mental health platforms receive a wide variety of user questions. Automatically identifying the type of question helps route users to appropriate resources and improves information retrieval systems.

This project predicts the question type from a user's mental health query.

---

## Dataset

Dataset: MHQA (Mental Health Question Answering Dataset)

Total Questions: 56,142

Classes:

| Class      | Description                                                    |
| ---------- | -------------------------------------------------------------- |
| Diagnostic | Questions related to diagnosis and identification of disorders |
| Factoid    | Questions seeking factual information                          |
| Preventive | Questions related to prevention and risk reduction             |
| Prognostic | Questions related to future outcomes and disease progression   |

---

## Data Analysis

* Total Samples: 56,142
* No Missing Values
* No Duplicate Questions
* Balanced Multi-Class Dataset

Class Distribution:

* Diagnostic: 18,557
* Preventive: 16,915
* Prognostic: 12,591
* Factoid: 8,079

---

## Model Architecture

Model: microsoft/deberta-v3-base

Training Strategy:

* Stratified Train/Validation/Test Split
* Class Weighted Cross Entropy Loss
* Early Stopping
* Transformer Fine-Tuning
* Best Model Selection Based on Weighted F1 Score

---

## Performance

Test Set Results:

* Accuracy: 79.14%
* Weighted F1 Score: 79.23%

---

## Technologies Used

* Python
* PyTorch
* Hugging Face Transformers
* Scikit-Learn
* Pandas
* NumPy
* Streamlit

---

## Project Structure

MentalHealthClassifier/

├── model/

├── app.py

├── requirements.txt

├── README.md

└── screenshots/

---

## Installation

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Example Predictions

Input:

"What are the symptoms of depression?"

Output:

Factoid

Input:

"How can anxiety be prevented?"

Output:

Preventive

Input:

"How is schizophrenia diagnosed?"

Output:

Diagnostic

---

## Future Improvements

* Mental Health Question Detection Module
* Confidence Score Visualization
* Explainable AI (XAI)
* Multi-label Classification
* Web Deployment

---

## Author

Bashaboina Renuka
B.Tech – Artificial Intelligence & Machine Learning
