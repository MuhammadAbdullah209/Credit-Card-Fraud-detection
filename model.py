import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score
)

from imblearn.over_sampling import SMOTE
import joblib


# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("creditcard.csv")

print("Dataset Loaded")
print("Shape:", df.shape)
print(df.head())


# =========================
# DATA CLEANING
# =========================
print("\nChecking Missing Values:")
print(df.isnull().sum())

df = df.dropna()
print("Missing values removed (if any)")


# =========================
# CLASS DISTRIBUTION
# =========================
print("\nClass Distribution:")
print(df['Class'].value_counts())

sns.countplot(x='Class', data=df)
plt.title("Fraud vs Non-Fraud Transactions")
plt.show()


# =========================
# FEATURE & TARGET
# =========================
X = df.drop('Class', axis=1)
y = df['Class']


# =========================
# SCALING (ALL FEATURES)
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)


# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# SMOTE (IMBALANCE HANDLING)
# =========================
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())


# =========================
# LOGISTIC REGRESSION
# =========================
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_smote, y_train_smote)

lr_pred = lr_model.predict(X_test)
lr_prob = lr_model.predict_proba(X_test)[:, 1]

lr_acc = accuracy_score(y_test, lr_pred)
lr_roc = roc_auc_score(y_test, lr_prob)

print("\n==============================")
print("LOGISTIC REGRESSION RESULTS")
print("==============================")
print("Accuracy:", lr_acc * 100, "%")
print("ROC-AUC:", lr_roc)
print(classification_report(y_test, lr_pred))

cm_lr = confusion_matrix(y_test, lr_pred)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues')
plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# =========================
# RANDOM FOREST
# =========================
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_smote, y_train_smote)

rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

rf_acc = accuracy_score(y_test, rf_pred)
rf_roc = roc_auc_score(y_test, rf_prob)

print("\n==============================")
print("RANDOM FOREST RESULTS")
print("==============================")
print("Accuracy:", rf_acc * 100, "%")
print("ROC-AUC:", rf_roc)
print(classification_report(y_test, rf_pred))

cm_rf = confusion_matrix(y_test, rf_pred)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens')
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# =========================
# MODEL COMPARISON
# =========================
print("\n==============================")
print("MODEL COMPARISON")
print("==============================")
print("Logistic Regression Accuracy:", lr_acc * 100, "%")
print("Random Forest Accuracy:", rf_acc * 100, "%")
print("Logistic Regression ROC-AUC:", lr_roc)
print("Random Forest ROC-AUC:", rf_roc)


# =========================
# SAVE BEST MODEL
# =========================
joblib.dump(rf_model, "credit_card_fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and scaler saved successfully!")
