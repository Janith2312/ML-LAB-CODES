import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ===============================
# LOAD USA HOUSING DATASET
# ===============================
data_path = r"C:\Users\Jainth\Downloads\housing.csv.zip"  # change if needed
df = pd.read_csv(data_path)

print("First 5 rows of dataset:")
print(df.head())

# ===============================
# DROP ADDRESS COLUMN
# ===============================
df.drop('Address', axis=1, inplace=True)

# ===============================
# HANDLE MISSING VALUES
# ===============================
df.fillna(df.mean(numeric_only=True), inplace=True)

print("\nMissing values after handling:")
print(df.isnull().sum())

# ===============================``
# SPLIT FEATURES & TARGET
# ===============================
y = df['Price']
X = df.drop('Price', axis=1)

# ===============================
# TRAIN-TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
    
print("\nTraining and testing data split completed.")

# ===============================
# FEATURE SCALING
# ===============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# TASK 1: MULTIPLE LINEAR REGRESSION
# ============================================
linear_model = LinearRegression()
linear_model.fit(X_train_scaled, y_train)

y_pred_linear = linear_model.predict(X_test_scaled)

mse_linear = mean_squared_error(y_test, y_pred_linear)
r2_linear = r2_score(y_test, y_pred_linear)

print("\n--- Multiple Linear Regression Results ---")
print("Mean Squared Error (MSE):", mse_linear)
print("R² Score:", r2_linear)

# ============================================
# TASK 2: POLYNOMIAL REGRESSION (DEGREE = 2)
# ============================================
poly = PolynomialFeatures(degree=2, include_bias=False)

X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)

y_pred_poly = poly_model.predict(X_test_poly)

mse_poly = mean_squared_error(y_test, y_pred_poly)
r2_poly = r2_score(y_test, y_pred_poly)

print("\n--- Polynomial Regression (Degree 2) Results ---")
print("Mean Squared Error (MSE):", mse_poly)
print("R² Score:", r2_poly)

# ============================================
# TASK 3: MODEL COMPARISON
# ============================================
results = pd.DataFrame({
    "Model": [
        "Multiple Linear Regression",
        "Polynomial Regression (Degree 2)"
    ],
    "MSE": [
        mse_linear,
        mse_poly
    ],
    "R2 Score": [
        r2_linear,
        r2_poly
    ]
})

print("\n--- Model Comparison ---")
print(results)
