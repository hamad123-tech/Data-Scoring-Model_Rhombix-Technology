# Data-Scoring-Model_Rhombix-Technology! 
# ================================
# Task 2: Credit Scoring Model with 100 Rows
# ================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Step 1: Generate synthetic dataset
np.random.seed(42)  # reproducibility

n = 100  # number of rows

income = np.random.randint(1500, 15000, n)
debt = np.random.randint(200, 5000, n)
credit_history = np.random.choice([0, 1], size=n, p=[0.3, 0.7])  # 70% good history

# Rule-based target: if income > debt*2 and good credit history → likely creditworthy
creditworthy = [
    1 if (income[i] > 2 * debt[i] and credit_history[i] == 1) else 0
    for i in range(n)
]

df = pd.DataFrame({
    'income': income,
    'debt': debt,
    'credit_history': credit_history,
    'creditworthy': creditworthy
})

print("📊 Dataset Preview:")
print(df.head())

# Step 2: Features & Target
X = df[['income', 'debt', 'credit_history']]
y = df['creditworthy']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 4: Scale the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 5: Train Models
log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)
y_pred_log = log_model.predict(X_test_scaled)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# Step 6: Evaluation
print("\n🔹 Logistic Regression Results")
print("Accuracy:", accuracy_score(y_test, y_pred_log))
print(classification_report(y_test, y_pred_log))

print("\n🔹 Random Forest Results")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# Step 7: Confusion Matrix (Random Forest)
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Step 8: Feature Importance
feature_importance = pd.Series(rf_model.feature_importances_, index=X.columns)
feature_importance.plot(kind='bar', title="Feature Importance", figsize=(6,4), color="teal")
plt.show()
