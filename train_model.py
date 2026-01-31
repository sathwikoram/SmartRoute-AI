import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# SETTINGS

DATA_FILE = "data/tickets.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42

CATEGORY_MODEL_FILE = "models/category_model.pkl"
URGENCY_MODEL_FILE = "models/urgency_model.pkl"

REPORT_FILE = "reports/model_metrics_report.txt"
CM_CATEGORY_FILE = "reports/confusion_matrix_category.png"
CM_URGENCY_FILE = "reports/confusion_matrix_urgency.png"

MIS_CAT_FILE = "reports/misclassified_category.csv"
MIS_URG_FILE = "reports/misclassified_urgency.csv"


# LOAD DATA

df = pd.read_csv(DATA_FILE)

required_cols = ["text", "category", "urgency"]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

df["text"] = df["text"].astype(str).str.strip()
df = df[df["text"] != ""].reset_index(drop=True)

X = df["text"]
y_cat = df["category"]
y_urg = df["urgency"]

print("Dataset size:", len(df))
print("Category classes:", y_cat.unique())
print("Urgency classes:", y_urg.unique())

# TRAIN / TEST SPLIT

X_train, X_test, y_cat_train, y_cat_test = train_test_split(
    X, y_cat,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_cat
)

_, _, y_urg_train, y_urg_test = train_test_split(
    X, y_urg,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_urg
)

# TF-IDF (STRONG SETUP)

tfidf_params = dict(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.9,
    sublinear_tf=True
)

# CATEGORY MODEL (Logistic Regression – BEST FOR TEXT)

category_model = Pipeline([
    ("tfidf", TfidfVectorizer(**tfidf_params)),
    ("clf", LogisticRegression(
        max_iter=1500,
        C=2.5,
        class_weight="balanced",
        solver="lbfgs"
    ))
])

# URGENCY MODEL (Random Forest – OPTIMIZED)

urgency_model = Pipeline([
    ("tfidf", TfidfVectorizer(**tfidf_params)),
    ("clf", RandomForestClassifier(
        n_estimators=500,
        max_depth=30,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

# TRAIN MODELS

print("\nTraining Category Model...")
category_model.fit(X_train, y_cat_train)

print("Training Urgency Model (Random Forest)...")
urgency_model.fit(X_train, y_urg_train)


# PREDICTIONS

cat_train_pred = category_model.predict(X_train)
cat_test_pred = category_model.predict(X_test)

urg_train_pred = urgency_model.predict(X_train)
urg_test_pred = urgency_model.predict(X_test)

cat_test_prob = category_model.predict_proba(X_test)
urg_test_prob = urgency_model.predict_proba(X_test)

cat_conf = np.max(cat_test_prob, axis=1)
urg_conf = np.max(urg_test_prob, axis=1)

# METRICS

cat_train_acc = accuracy_score(y_cat_train, cat_train_pred)
cat_test_acc = accuracy_score(y_cat_test, cat_test_pred)

urg_train_acc = accuracy_score(y_urg_train, urg_train_pred)
urg_test_acc = accuracy_score(y_urg_test, urg_test_pred)

cat_report = classification_report(y_cat_test, cat_test_pred, zero_division=0)
urg_report = classification_report(y_urg_test, urg_test_pred, zero_division=0)

print("\nCATEGORY MODEL")
print("Train Accuracy:", round(cat_train_acc, 4))
print("Test Accuracy:", round(cat_test_acc, 4))
print(cat_report)

print("\nURGENCY MODEL (Random Forest)")
print("Train Accuracy:", round(urg_train_acc, 4))
print("Test Accuracy:", round(urg_test_acc, 4))
print(urg_report)

# SAVE METRICS REPORT

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write("CATEGORY MODEL PERFORMANCE\n")
    f.write(f"Train Accuracy: {cat_train_acc:.4f}\n")
    f.write(f"Test Accuracy: {cat_test_acc:.4f}\n\n")
    f.write(cat_report)

    f.write("\n\nURGENCY MODEL PERFORMANCE\n")
    f.write(f"Train Accuracy: {urg_train_acc:.4f}\n")
    f.write(f"Test Accuracy: {urg_test_acc:.4f}\n\n")
    f.write(urg_report)

# CONFUSION MATRIX FUNCTION

def save_cm(y_true, y_pred, title, path):
    labels = sorted(list(set(y_true)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(10, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

save_cm(y_cat_test, cat_test_pred, "Category Confusion Matrix", CM_CATEGORY_FILE)
save_cm(y_urg_test, urg_test_pred, "Urgency Confusion Matrix", CM_URGENCY_FILE)

# MISCLASSIFIED SAMPLES

pd.DataFrame({
    "text": X_test.values,
    "actual_category": y_cat_test.values,
    "predicted_category": cat_test_pred,
    "confidence": np.round(cat_conf, 3)
}).query("actual_category != predicted_category") \
 .sort_values("confidence", ascending=False) \
 .to_csv(MIS_CAT_FILE, index=False)

pd.DataFrame({
    "text": X_test.values,
    "actual_urgency": y_urg_test.values,
    "predicted_urgency": urg_test_pred,
    "confidence": np.round(urg_conf, 3)
}).query("actual_urgency != predicted_urgency") \
 .sort_values("confidence", ascending=False) \
 .to_csv(MIS_URG_FILE, index=False)

# SAVE MODELS

joblib.dump(category_model, CATEGORY_MODEL_FILE)
joblib.dump(urgency_model, URGENCY_MODEL_FILE)

print("\nModels saved successfully")
print("CP7 training completed")
