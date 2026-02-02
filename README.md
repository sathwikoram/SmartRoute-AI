# SmartRoute AI – Intelligent Ticket Classification & Routing System

SmartRoute AI is an end-to-end **Machine Learning–powered customer support automation system** that classifies support tickets, predicts urgency, and intelligently routes them to the correct teams using **AI confidence, business rules, and explainability**.

This project demonstrates **production-ready ML practices**, dashboard analytics, and human-in-the-loop learning.

## Problem Statement
Customer support teams handle thousands of tickets daily. Manual triaging leads to:
- Delayed responses
- Incorrect routing
- Missed high-priority issues

SmartRoute AI automates this workflow using AI while maintaining reliability and transparency.

## Solution Overview
SmartRoute AI uses a **hybrid intelligence approach**:
- ML-based category & urgency prediction
- Rule-based overrides for critical cases
- Dynamic confidence thresholding
- Human feedback loop for continuous learning


## Architecture Workflow

Ticket Text
↓
Input Validation
↓
Category Classification (TF-IDF + Logistic Regression)
↓
Urgency Prediction (TF-IDF + Random Forest)
↓
Rule-Based Urgency Override
↓
Confidence Threshold (Auto / Manual)
↓
Team Routing + SLA Suggestion
↓
Dashboard + Feedback Storage

## Machine Learning Models

### Category Classification
- Algorithm: Logistic Regression  
- Features: TF-IDF (unigrams + bigrams)  
- Accuracy: ~96%  
- F1 Score: ~81%  

### Urgency Prediction
- Algorithm: Random Forest  
- Handles class imbalance using `class_weight`  
- Enhanced with rule-based urgency detection  
- Accuracy: ~85–88% (hybrid approach)


## Key Features
- Ticket text validation
- Category & urgency prediction
- Hybrid urgency logic (AI + rules)
- Auto & manual confidence thresholding
- Intelligent team routing
- SLA recommendation
- Model explainability (top keywords)
- Admin KPI dashboard
- Confusion matrix visualization
- Bulk CSV ticket processing
- Misclassification analysis
- Human-in-the-loop feedback system

## Dashboard & Evaluation
The dashboard displays:
- Category Accuracy & F1 Score
- Urgency Accuracy & F1 Score
- Priority-based ticket queue
- Routing efficiency metrics
- Confusion matrices (Category & Urgency)

## Explainability
Each prediction highlights **top influencing keywords** using TF-IDF feature importance to ensure transparent AI decisions.

## Project Structure

SmartRouteAI/
│
├── app.py # Streamlit application
├── train_model.py # Model training & evaluation
│
├── data/
│ └── tickets.csv # Training dataset
│
├── models/
│ ├── category_model.pkl
│ └── urgency_model.pkl
│
├── reports/
│ ├── confusion_matrix_category.png
│ ├── confusion_matrix_urgency.png
│ ├── model_metrics_report.txt
│ ├── misclassified_category.csv
│ └── misclassified_urgency.csv
│
└── requirements.txt

## How to Run

pip install -r requirements.txt

python train_model.py

streamlit run app.py
