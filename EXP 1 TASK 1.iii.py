import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Patch

coeffs = np.array([[1,1,1],[1,1,1],[1,1,1]])
consts = [1,2,3]

x_vals = np.linspace(-5,5,20)
y_vals = np.linspace(-5,5,20)
X, Y = np.meshgrid(x_vals, y_vals)

fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d")   # FIXED

colors = ["red", "green", "blue"]

for i in range(3):
    a, b, c = coeffs[i]
    d = consts[i]
    Z = (d - a * X - b * Y) / c
    ax.plot_surface(X, Y, Z, alpha=0.5, color=colors[i])

ax.set_xlabel("X-axis")
ax.set_ylabel("Y-axis")
ax.set_zlabel("Z-axis")
ax.set_title("Case (a): No Solution - Parallel Planes")

# FIXED: facecolor keyword
legend_elements = [Patch(facecolor=colors[i], label=f"Plane {i+1}") for i in range(3)]
ax.legend(handles=legend_elements)

plt.tight_layout()
plt.show()
