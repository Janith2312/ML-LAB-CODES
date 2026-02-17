import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,mean_absolute_error, r2_score

# TASK 1
np.random.seed(42)

X = np.random.uniform(-10, 10, 500).reshape(-1, 1)

y_true = 0.5 * X**3 - X**2 + 2
noise = np.random.normal(0, 20, X.shape)
y = y_true + noise

plt.scatter(X, y, color='blue', label='Noisy Data', alpha=0.5)
plt.title('Generated Data Points')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()

# TASK 2
def polynomial_regression(X,y,degree):
    
    poly_features = PolynomialFeatures(degree=degree)
    X_poly = poly_features.fit_transform(X)

    model = LinearRegression()
    model.fit(X_poly, y)

    y_pred = model.predict(X_poly)

    mse = mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    return model, y_pred, mse, mae, r2

degrees = [1, 3, 13]
results = {}
for d in degrees:
    model, y_pred, mse, mae, r2 = polynomial_regression(X, y, d)
    results[d] = {"model": model, "MSE": mse, "MAE": mae, "R2": r2}


    # Visualization
    plt.scatter(X, y, color='lightgray', alpha=0.5, label="Data")
    sorted_idx = X[:, 0].argsort()
    plt.plot(X[sorted_idx], y_pred[sorted_idx], label=f"Degree {d}")
    plt.title(f"Polynomial Regression (degree={d})")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.legend()
    plt.show()

# TASK 3: Display Performance Metrics

for d in results:
    print(f"\nPolynomial Degree: {d}")
    print(f"Mean Squared Error: {results[d]['MSE']:.2f}")
    print(f"Mean Absolute Error: {results[d]['MAE']:.2f}")
    print(f"R^2 Score: {results[d]['R2']:.4f}\n")   

