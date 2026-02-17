import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

x_uniform = np.random.uniform(0, 1, 10000)
y_uniform = np.random.uniform(0, 1, 10000)

mean_x = np.mean(x_uniform)
mean_y = np.mean(y_uniform)

median_x = np.median(x_uniform)
median_y = np.median(y_uniform)

print("Uniform Distribution (Without Outliers):")
print(f"Mean(x, y) = ({mean_x:.4f}, {mean_y:.4f})")
print(f"Median(x, y) = ({median_x:.4f}, {median_y:.4f})")

plt.figure(figsize=(6, 6))
plt.scatter(x_uniform, y_uniform, alpha=0.3, label="Uniform Points")
plt.title("Uniform Distribution (Without Outliers)")
plt.xlabel("x")
plt.ylabel("y")
plt.grid(True)
plt.legend()
plt.show()
