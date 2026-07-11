import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# Load Dataset
columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]

df = pd.read_csv(
    "processed.cleveland.data",
    names=columns,
    na_values="?"
)

# Exploratory Data Analysis we find multiple null values 

print("\n")
print("Dataset Information")
print(df.info())

print("\n")
print("Statistical Summary")
print(df.describe())

print("\n")
print("Missing Values")
print(df.isnull().sum())

print("\nTotal Missing Values:", df.isnull().sum().sum())

# Handle Missing Values
for column in df.columns:
    df[column] = df[column].fillna(df[column].median())    # in such datas median is better than mean and we cant skip them since small sample 

print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# Separate Features and Target      (Target in data is the severity of heart diseases from 0-4) 

X = df.drop("target", axis=1)

# Convert target into binary classification
# 0 = No Heart Disease
# 1 = Heart Disease

y = (df["target"] > 0).astype(int)

# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y        # Makes the diseased people in same propotion in both training and testing set 
)

# Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Build Logistic Regression Model

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# Train Model
model.fit(X_train, y_train)

# Predictions

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Model Evaluation

print("\n")
print("Model Performance")
print("\n")

print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score : {f1_score(y_test, y_pred):.4f}")
print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")

# Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Disease", "Disease"],
    yticklabels=["No Disease", "Disease"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# Classification Report

print("\nClassification Report")
print(classification_report(y_test, y_pred))

# ROC Curve

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(6,5))

plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc_score(y_test, y_prob):.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

# Sample Predictions

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nFirst 10 Predictions")
print(results.head(10))

# Accuracy : 0.8689
# Precision: 0.8125
# Recall   : 0.9286
# F1 Score : 0.8667
# ROC-AUC  : 0.9513        All scores for reference in testing data