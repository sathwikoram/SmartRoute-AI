import streamlit as st
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import re
import os

# Ensure folders exist

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Save feedback to CSV

def save_feedback_to_csv(ticket_text, category_pred, urgency_pred, feedback_label):
    path = "data/feedback.csv"

    row = pd.DataFrame([{
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "text": ticket_text,
        "predicted_category": category_pred,
        "predicted_urgency": urgency_pred,
        "feedback": feedback_label
    }])

    if os.path.exists(path):
        old = pd.read_csv(path)
        row = pd.concat([old, row], ignore_index=True)

    row.to_csv(path, index=False)

# Read model metrics (Accuracy + F1)

def read_model_metrics():
    path = "reports/model_metrics_report.txt"
    if not os.path.exists(path):
        return None

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    def extract(pattern):
        m = re.search(pattern, text, re.S)
        return float(m.group(1)) if m else None

    return {
        "category_accuracy": extract(r"CATEGORY MODEL PERFORMANCE.*?Accuracy:\s*([0-9.]+)"),
        "urgency_accuracy": extract(r"URGENCY MODEL PERFORMANCE.*?Accuracy:\s*([0-9.]+)"),
        "category_f1": extract(r"CATEGORY MODEL PERFORMANCE.*?weighted avg.*?([0-9.]+)"),
        "urgency_f1": extract(r"URGENCY MODEL PERFORMANCE.*?weighted avg.*?([0-9.]+)"),
        "raw_text": text
    }

# Dynamic threshold (AUTO MODE)

def get_dynamic_threshold(conf):
    base = 0.45
    auto = base + (conf - 0.5) * 0.2
    return max(0.3, min(0.7, auto))


# Ticket validation

def is_valid_ticket(text):
    text = str(text).lower().strip()
    if len(text) < 15 or len(text.split()) < 3:
        return False

    keywords = [
        "login", "otp", "error", "issue", "problem", "failed",
        "payment", "refund", "delivery", "tracking", "bug"
    ]
    return any(k in text for k in keywords)

# Rule-based urgency (Hybrid)

def rule_based_urgency(text):
    text = text.lower()

    if any(w in text for w in ["urgent", "asap", "immediately", "deducted", "charged twice"]):
        return "High"

    if any(w in text for w in ["query", "information", "how to"]):
        return "Low"

    return None

# Explainability (TF-IDF)

def get_top_keywords(text, model, top_n=7):
    tfidf = model.named_steps["tfidf"]
    vec = tfidf.transform([text])
    names = np.array(tfidf.get_feature_names_out())
    idx = np.argsort(vec.toarray()[0])[-top_n:][::-1]
    return names[idx]

# Load models

category_model = joblib.load("models/category_model.pkl")
urgency_model = joblib.load("models/urgency_model.pkl")

# Team routing map

TEAM_MAP = {
    "Login Issue": "Tech Support",
    "Technical Bug": "Engineering Support",
    "Billing/Payment": "Billing Team",
    "Refund": "Billing Team",
    "Delivery": "Operations Team",
    "Returns/Replacement": "Operations Team",
    "Account Management": "Account Team",
    "Subscription": "Billing Team",
    "Others": "General Support"
}


# Streamlit config

st.set_page_config(page_title="SmartRoute AI", layout="wide")
st.title("SmartRoute AI - Ticket Classification and Routing")


# Session state init

if "ticket_history" not in st.session_state:
    st.session_state.ticket_history = []

if "last_predicted_text" not in st.session_state:
    st.session_state.last_predicted_text = None


# Sidebar

page = st.sidebar.radio(
    "Go to",
    ["Ticket Analyzer", "Ticket Queue Dashboard", "Bulk Ticket Upload"]
)

threshold_mode = st.sidebar.radio("Threshold Mode", ["Manual", "Auto"])
manual_threshold = st.sidebar.slider("Manual Threshold", 0.1, 0.8, 0.4)


# PAGE 1: Ticket Analyzer

if page == "Ticket Analyzer":
    text = st.text_area("Enter ticket text")

    if st.button("Predict"):
        if not is_valid_ticket(text):
            st.error("Invalid support ticket")
            st.stop()

        # Category prediction
        cat = category_model.predict([text])[0]
        cat_conf = float(np.max(category_model.predict_proba([text])[0]))

        # Urgency prediction (Hybrid)
        rule_urg = rule_based_urgency(text)
        if rule_urg:
            urg = rule_urg
            urg_conf = 0.95
        else:
            urg = urgency_model.predict([text])[0]
            urg_conf = float(np.max(urgency_model.predict_proba([text])[0]))

        # Threshold logic
        threshold = get_dynamic_threshold(cat_conf) if threshold_mode == "Auto" else manual_threshold

        team = TEAM_MAP.get(cat, "General Support")
        if cat_conf < threshold:
            team = "General Support"

        st.success("Prediction successful")
        st.info(f"AI Confidence: {cat_conf:.2f} | Active Threshold: {threshold:.2f}")

        c1, c2, c3 = st.columns(3)
        c1.metric("Category", cat)
        c2.metric("Urgency", urg)
        c3.metric("Assigned Team", team)

        st.write("Top Keywords:", ", ".join(get_top_keywords(text, category_model)))

        # Prevent duplicate insert
        if st.session_state.last_predicted_text != text:
            st.session_state.ticket_history.append({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "text": text,
                "category": cat,
                "urgency": urg,
                "team": team,
                "category_confidence": round(cat_conf * 100, 2),
                "urgency_confidence": round(urg_conf * 100, 2)
            })
            st.session_state.last_predicted_text = text

# PAGE 2: Ticket Queue Dashboard

elif page == "Ticket Queue Dashboard":
    metrics = read_model_metrics()

    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Category Accuracy", f"{metrics['category_accuracy']*100:.1f}%")
        m2.metric("Category F1", f"{metrics['category_f1']*100:.1f}%")
        m3.metric("Urgency Accuracy", f"{metrics['urgency_accuracy']*100:.1f}%")
        m4.metric("Urgency F1", f"{metrics['urgency_f1']*100:.1f}%")

    df = pd.DataFrame(st.session_state.ticket_history)
    st.dataframe(df, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.image("reports/confusion_matrix_category.png", use_container_width=True)
    with col2:
        st.image("reports/confusion_matrix_urgency.png", use_container_width=True)

# PAGE 3: Bulk Ticket Upload (FULL AI PREDICTION)

else:
    file = st.file_uploader("Upload CSV", type="csv")

    if file:
        df = pd.read_csv(file)

        for t in df["text"].astype(str):
            if not is_valid_ticket(t):
                continue

            cat = category_model.predict([t])[0]
            cat_conf = float(np.max(category_model.predict_proba([t])[0]))

            rule_urg = rule_based_urgency(t)
            if rule_urg:
                urg = rule_urg
                urg_conf = 0.95
            else:
                urg = urgency_model.predict([t])[0]
                urg_conf = float(np.max(urgency_model.predict_proba([t])[0]))

            threshold = get_dynamic_threshold(cat_conf) if threshold_mode == "Auto" else manual_threshold

            team = TEAM_MAP.get(cat, "General Support")
            if cat_conf < threshold:
                team = "General Support"

            st.session_state.ticket_history.append({
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "text": t,
                "category": cat,
                "urgency": urg,
                "team": team,
                "category_confidence": round(cat_conf * 100, 2),
                "urgency_confidence": round(urg_conf * 100, 2)
            })

        st.success("Bulk tickets predicted using AI and added to dashboard")
