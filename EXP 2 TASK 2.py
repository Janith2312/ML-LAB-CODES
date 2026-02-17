import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv('C:/Users/Jainth/Downloads/Salary_Data.csv')
print(data)
print(data.columns) 
independent = data[["YearsExperience"]]   
dependent = data[["Salary"]]             
plt.scatter(independent, dependent)
plt.xlabel('YearsExperience', fontsize=20)
plt.ylabel('Salary', fontsize=20)
plt.show()
from sklearn.model_selection import train_test_split
