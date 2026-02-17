import numpy as np
import matplotlib.pyplot as plt

x_vals= np.linspace(-10,10,100)

y1 = (6 - 2 * x_vals) / 3
y2 = (-8 + 4 * x_vals)
A = np.array([[2, 3], [-4, 1]])
B = np.array([6, -8])
x, y = np.linalg.solve(A, B)

plt.figure(figsize=(8,6))
plt.plot(x_vals, y1, label = "2x + 3y = 6", color = "blue")
plt.plot(x_vals, y2, label = "-4x + y = -8", color = "red")
plt.scatter(x, y, color="black", label=f"Solution: ({x:.2f}, {y:.2f})", zorder=5)   # black point (dot)
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)
plt.grid(color='gray', linestyle='--', linewidth=0.5)
plt.xlabel("x-axis")
plt.ylabel("y-axis")
plt.title("Intersection of Two Lines")
plt.legend()
plt.show()