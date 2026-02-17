import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Replace this with the full path to your image file
image_path = r"D:\Downloads\Screenshot 2026-02-10 163645.jpg" # ← Change this

# Load and display the image
img = mpimg.imread(image_path)
plt.imshow(img)
plt.axis('off')  # Hide axes
plt.show()

# -----------------------------
# a) Load and Preprocess Dataset
# -----------------------------
file_path = r"D:\Downloads\heart_disease_dataset.zip"   # change if needed
df = pd.read_csv(file_path)

# Drop missing values if any
df = df.dropna()

# Remove target column if present (commonly 'target' in Heart dataset)
if 'target' in df.columns:
    X = df.drop('target', axis=1)
else:
    X = df.copy()

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# b) Apply K-Means & Determine Optimal K
# -----------------------------
sil_scores = {}
for k in range(2, 11):  # check K from 2 to 10
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    sil = silhouette_score(X_scaled, labels)
    sil_scores[k] = sil

# Plot silhouette scores
plt.figure(figsize=(6, 4))
plt.plot(list(sil_scores.keys()), list(sil_scores.values()), marker='o')
plt.title("Silhouette Score vs Number of Clusters (K)")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Silhouette Score")
plt.show()

# Pick best K (highest silhouette)
best_k = max(sil_scores, key=sil_scores.get)
print("Optimal number of clusters (K):", best_k)

# Fit KMeans with best_k
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# -----------------------------
# c) Dimensionality Reduction using PCA
# -----------------------------
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# -----------------------------
# d) Visualize the Clusters in 2D
# -----------------------------
plt.figure(figsize=(7, 5))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=cluster_labels,
                palette="Set2", s=60, alpha=0.8, edgecolor="k")
plt.title(f"Heart Dataset Clusters (K={best_k}) after PCA")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.legend(title="Cluster")
plt.show()