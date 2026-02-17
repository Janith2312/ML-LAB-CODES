import numpy as np
import matplotlib.pyplot as plt

X = np.array([1,2,4,6,7])
Y = np.array([2,3,5,2,3])

m = 0.0
c = 0.0
alpha = 0.01
epochs = 1000
n = len(X)

for _ in range(epochs):
    Y_pred = m * X + c
    error = Y - Y_pred
    dm = (-2/n) * sum(X * (error))
    dc = (-2/n) * sum(error)
    m = m - alpha * dm
    c = c - alpha * dc

print(f"Slope (m): {m:.4f}")
print(f"Intercept (c): {c:.4f}")
Y_pred = m*X + c
plt.scatter(X, Y, color='blue', label='Actual Data')
plt.plot(X, Y_pred, color='red', label='Linear Regression')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.show()
plt.grid(True)
plt.title('Linear Regression using Gradient Descent')