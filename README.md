# IT Support Ticket NLP Classifier

An end-to-end **Natural Language Processing (NLP)** and **Machine Learning** project designed to automatically classify IT support tickets into operational categories.

This project was built to simulate a real-world enterprise service desk classification workflow, starting from synthetic data prototyping and progressing to a real public customer support dataset.

---

## Project Objective

The goal of this project is to build an intelligent text classification system that automatically routes support tickets into the appropriate operational category.

The model predicts one of the following ticket types:

- **Incident**
- **Request**
- **Problem**
- **Change**

This helps organizations improve:

- ticket routing
- SLA response times
- service desk efficiency
- operational analytics
- incident triaging

---

## Business Problem

IT support teams often receive hundreds or thousands of tickets daily.

Manually classifying these tickets can lead to:

- slower response times
- routing errors
- SLA breaches
- increased operational costs

This project uses **NLP + Machine Learning** to automate ticket classification and improve service desk operations.

---

## Project Workflow

The project was developed in **two major phases**.

---

# Phase 1 — Synthetic Dataset Prototype

The first phase focused on validating the NLP workflow using a synthetic dataset.

This helped establish the pipeline architecture before moving to real-world data.

### Steps completed
- Synthetic ticket data generation
- text preprocessing
- TF-IDF feature engineering
- Logistic Regression baseline model
- evaluation
- confusion matrix
- error analysis

---

## Synthetic Dataset Categories

The synthetic dataset included the following classes:

- Network Issue
- Security Incident
- Hardware Issue
- Access Request
- Service Request
- Software/Application Issue

---

## Why Synthetic Data First?

Synthetic data was used to:

- validate pipeline design
- test preprocessing logic
- confirm model training flow
- build reusable modules

This mirrors real-world ML engineering workflows where prototyping often starts before production data is available.

---

# Phase 2 — Public Dataset Model

The second phase moved to a **real-world public customer support ticket dataset**.

The dataset included:

- ticket subject
- ticket body
- ticket type
- language
- priority
- queue

The English subset of the multilingual dataset was used for training.

---

## Final Public Dataset Classes

The final deployed model predicts:

- **Incident**
- **Request**
- **Problem**
- **Change**

---

## Dataset Summary

### Public Dataset Size
**16,338 records**

### Class Distribution
```text
Incident    6571
Request     4665
Problem     3397
Change      1705
```

This class imbalance motivated model tuning.

---

# Technology Stack

This project was built using:

- **Python**
- **pandas**
- **scikit-learn**
- **joblib**
- **Streamlit**

---

# Text Preprocessing

The following preprocessing steps were applied:

- lowercase conversion
- punctuation removal
- whitespace normalization
- missing value handling
- text field combination (`subject + body`)

Example:

```text
Subject: Login issue
Body: Users cannot access ERP
```

Combined as:

```text
Login issue Users cannot access ERP
```

---

# Feature Engineering

Text was converted into numerical features using:

## TF-IDF Vectorization

```python
TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)
```

This captures:

- single words
- bi-grams
- word importance
- document-level weighting

---

# Model Selection

The classification model used was:

## Logistic Regression

Chosen because it performs strongly on text classification tasks and provides probability scores.

---

# Model Training

Two versions of the model were trained.

---

## 1. Baseline Logistic Regression

### Performance
```text
Accuracy: 86.54%
```

### Classification Report
```text
Change       Precision: 1.00   Recall: 0.96
Incident     Precision: 0.79   Recall: 0.92
Problem      Precision: 0.78   Recall: 0.53
Request      Precision: 0.99   Recall: 1.00
```

---

## 2. Balanced Logistic Regression (Final Model)

To improve weak class performance, class balancing was introduced:

```python
class_weight="balanced"
```

---

## Final Model Performance
```text
Accuracy: 86.81%
```

### Classification Report
```text
Change       Precision: 0.99   Recall: 0.98
Incident     Precision: 0.86   Recall: 0.80
Problem      Precision: 0.67   Recall: 0.76
Request      Precision: 0.99   Recall: 1.00
```

---

# Key Improvement

The major improvement was on the **Problem** class.

## Before
```text
Recall: 0.53
```

## After
```text
Recall: 0.76
```

This demonstrates strong model tuning and performance optimization.

---

# Why the Balanced Model Was Chosen

The balanced model was selected as the final production model because it:

- improved overall accuracy
- significantly improved weak class recall
- produced more balanced class performance
- reduced false negatives for Problem tickets

---

# Error Analysis

A dedicated evaluation step was performed to inspect:

- confusion matrix
- misclassified examples
- class overlap
- label confusion

This revealed that **Problem** tickets were often confused with **Incident** tickets.

This insight directly informed model tuning.

---

# Deployment

The project includes a **Streamlit web application** for real-time prediction.

Users can:

- paste ticket text
- click **Predict**
- view predicted category
- see confidence scores

---

# Run the App Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
streamlit run app/streamlit_app.py
```

---

# Project Structure

```text
it-ticket-nlp-classifier/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── public/
│
├── src/
│   ├── data_generation.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   ├── public_data_pipeline.py
│   ├── tune_model.py
│   └── predict.py
│
├── app/
│   └── streamlit_app.py
│
├── models/
│   ├── public_ticket_classifier_baseline.pkl
│   └── public_ticket_classifier_balanced.pkl
│
└── README.md
```

---

# Key Learnings

This project demonstrates:

- NLP workflow design
- text preprocessing
- feature engineering
- classification model tuning
- class imbalance handling
- error analysis
- deployment with Streamlit

---

# Future Improvements

Planned enhancements include:

- multilingual support (English + German)
- model comparison with SVM
- FastAPI deployment
- Docker containerization
- cloud deployment
- model monitoring dashboard

---

# Author

**Sylvester Kyeremeh**  
IT Project Manager | Data Science & NLP Enthusiast
