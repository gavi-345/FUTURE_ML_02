# FUTURE_ML_02 - Support Ticket Classification
# Internship Task 2: Automatically classify customer support tickets and assign priority levels.

import re
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score
import joblib


# 1. Load dataset
df = pd.read_csv("support_tickets.csv")
print("Dataset shape:", df.shape)
print(df.head())


# 2. Basic text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


df["clean_text"] = df["ticket_text"].apply(clean_text)


# 3. Category classification model
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["category"], test_size=0.2, random_state=42, stratify=df["category"]
)

category_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000))
])

category_model.fit(X_train, y_train)
category_pred = category_model.predict(X_test)

print("\nCATEGORY CLASSIFICATION RESULTS")
print("Accuracy:", accuracy_score(y_test, category_pred))
print(classification_report(y_test, category_pred))

cm = confusion_matrix(y_test, category_pred, labels=category_model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=category_model.classes_)
disp.plot(xticks_rotation=45)
plt.title("Category Classification Confusion Matrix")
plt.tight_layout()
plt.savefig("category_confusion_matrix.png")
plt.show()


# 4. Priority classification model
X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    df["clean_text"], df["priority"], test_size=0.2, random_state=42, stratify=df["priority"]
)

priority_model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000))
])

priority_model.fit(X_train_p, y_train_p)
priority_pred = priority_model.predict(X_test_p)

print("\nPRIORITY CLASSIFICATION RESULTS")
print("Accuracy:", accuracy_score(y_test_p, priority_pred))
print(classification_report(y_test_p, priority_pred))

cm_p = confusion_matrix(y_test_p, priority_pred, labels=priority_model.classes_)
disp_p = ConfusionMatrixDisplay(confusion_matrix=cm_p, display_labels=priority_model.classes_)
disp_p.plot()
plt.title("Priority Classification Confusion Matrix")
plt.tight_layout()
plt.savefig("priority_confusion_matrix.png")
plt.show()


# 5. Test with new tickets
sample_tickets = [
    "My account is locked and I need urgent access",
    "Can you send me the invoice for this month",
    "The app crashes whenever I open the dashboard",
    "Does the premium plan support team members?"
]

print("\nSAMPLE PREDICTIONS")
for ticket in sample_tickets:
    cleaned = clean_text(ticket)
    category = category_model.predict([cleaned])[0]
    priority = priority_model.predict([cleaned])[0]
    print(f"Ticket: {ticket}")
    print(f"Predicted Category: {category}")
    print(f"Predicted Priority: {priority}")
    print("-" * 50)


# 6. Save models
joblib.dump(category_model, "category_model.pkl")
joblib.dump(priority_model, "priority_model.pkl")
print("\nModels saved successfully.")