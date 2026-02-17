import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

data = pd.read_csv(r"D:\Downloads\heart_disease_dataset.zip")

X = data.drop("target", axis=1)
y = data["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "SVM": SVC(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)
}
result = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    result[name] = accuracy

print("Model Performance (Accuracy on test Set):")
for name, acc in result.items():
    print(f"{name}:{acc:.4f}")

best_model_name = max(result, key=result.get)
best_model = models[best_model_name]
print(f"\nBest Model: {best_model_name}")
print(f"Best Model Accuracy: {result[best_model_name]:.4f}")
print(f"\nDefault Parameters for {best_model_name}:")
print(best_model.get_params())