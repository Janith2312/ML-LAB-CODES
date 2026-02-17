import numpy as np
import matplotlib.pyplot as plt

A = np.array([[2,3],[-4,1]])
B = np.array([6,-8])

A_inv = np.linalg.inv(A)
solution = np.dot(A_inv, B)
x,y = solution

print(f"The solution is x = {x},y = {y}")
