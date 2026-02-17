import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
import os
import warnings
warnings.filterwarnings('ignore')

# Set Matplotlib backend for interactive plotting
plt.switch_backend('TkAgg')  # Use TkAgg for interactive plotting; change to 'Qt5Agg' if needed

# Verify dataset path
dataset_path = r"C:\Users\Jainth\Downloads\archive (2).zip\breast_cancer_data.csv"
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found at {dataset_path}. Please check the path.")

# Step 1: Load and preprocess the dataset
print("Loading dataset...")
data = pd.read_csv(dataset_path)
data = data.dropna()  # Remove any missing values
le = LabelEncoder()
data['diagnosis'] = le.fit_transform(data['diagnosis'])  # Encode M=1, B=0

# Define features and target
X = data.drop(['id', 'diagnosis'], axis=1)
y = data['diagnosis']

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 2: Feature analysis - Correlation matrix
print("Generating correlation matrix plot...")
plt.figure(figsize=(12, 8))
corr_matrix = X.corr()
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Matrix of Breast Cancer Features')
plt.savefig('correlation_matrix.png')
print(f"Saved correlation matrix to: {os.path.abspath('correlation_matrix.png')}")
plt.show()  # Display the plot
plt.close()

# Step 3: Select features with correlation > 0.6
high_corr_features = []
threshold = 0.6
for i in range(len(corr_matrix.columns)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) > threshold:
            colname_i = corr_matrix.columns[i]
            colname_j = corr_matrix.columns[j]
            if colname_i not in high_corr_features:
                high_corr_features.append(colname_i)
            if colname_j not in high_corr_features:
                high_corr_features.append(colname_j)

# If no features meet the threshold, use all features
if not high_corr_features:
    high_corr_features = X.columns.tolist()
print(f"High correlation features (> 0.6): {high_corr_features}")

# Subset data with high correlation features
X_train_high = X_train[high_corr_features]
X_test_high = X_test[high_corr_features]
X_train_high_scaled = scaler.fit_transform(X_train_high)
X_test_high_scaled = scaler.transform(X_test_high)

# Train logistic regression model
print("Training logistic regression model (correlation > 0.6)...")
model_high = LogisticRegression(random_state=42)
model_high.fit(X_train_high_scaled, y_train)

# Predict probabilities
y_pred_high = model_high.predict(X_test_high_scaled)
y_prob_high = model_high.predict_proba(X_test_high_scaled)[:, 1]

# Confusion matrix
print("Generating confusion matrix plot (correlation > 0.6)...")
cm_high = confusion_matrix(y_test, y_pred_high)
sns.heatmap(cm_high, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix (Correlation > 0.6)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix_high_corr.png')
print(f"Saved confusion matrix to: {os.path.abspath('confusion_matrix_high_corr.png')}")
plt.show()  # Display the plot
plt.close()

# Calculate metrics
accuracy_high = accuracy_score(y_test, y_pred_high)
precision_high = precision_score(y_test, y_pred_high)
recall_high = recall_score(y_test, y_pred_high)
f1_high = f1_score(y_test, y_pred_high)
tn, fp, fn, tp = cm_high.ravel()
specificity_high = tn / (tn + fp)
sensitivity_high = recall_high  # Sensitivity is same as recall

# Print metrics
print("\nMetrics for features with correlation > 0.6:")
print(f"Accuracy: {accuracy_high:.4f}")
print(f"Precision: {precision_high:.4f}")
print(f"Recall/Sensitivity: {recall_high:.4f}")
print(f"Specificity: {specificity_high:.4f}")
print(f"F1-Score: {f1_high:.4f}")

# ROC-AUC
print("Generating ROC curve plot (correlation > 0.6)...")
fpr_high, tpr_high, _ = roc_curve(y_test, y_prob_high)
roc_auc_high = auc(fpr_high, tpr_high)
plt.figure()
plt.plot(fpr_high, tpr_high, label=f'ROC curve (area = {roc_auc_high:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Correlation > 0.6)')
plt.legend(loc="lower right")
plt.savefig('roc_curve_high_corr.png')
print(f"Saved ROC curve to: {os.path.abspath('roc_curve_high_corr.png')}")
plt.show()  # Display the plot
plt.close()

# Step 4: Select features with correlation < 0.3
low_corr_features = []
for i in range(len(corr_matrix.columns)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) < 0.3:
            colname_i = corr_matrix.columns[i]
            colname_j = corr_matrix.columns[j]
            if colname_i not in low_corr_features:
                low_corr_features.append(colname_i)
            if colname_j not in low_corr_features:
                low_corr_features.append(colname_j)

# If no features meet the threshold, use first two features
if not low_corr_features:
    low_corr_features = X.columns.tolist()[:2]
print(f"Low correlation features (< 0.3): {low_corr_features}")

# Subset data with low correlation features
X_train_low = X_train[low_corr_features]
X_test_low = X_test[low_corr_features]
X_train_low_scaled = scaler.fit_transform(X_train_low)
X_test_low_scaled = scaler.transform(X_test_low)

# Train logistic regression model
print("Training logistic regression model (correlation < 0.3)...")
model_low = LogisticRegression(random_state=42)
model_low.fit(X_train_low_scaled, y_train)

# Predict probabilities
y_pred_low = model_low.predict(X_test_low_scaled)
y_prob_low = model_low.predict_proba(X_test_low_scaled)[:, 1]

# Confusion matrix
print("Generating confusion matrix plot (correlation < 0.3)...")
cm_low = confusion_matrix(y_test, y_pred_low)
sns.heatmap(cm_low, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix (Correlation < 0.3)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('confusion_matrix_low_corr.png')
print(f"Saved confusion matrix to: {os.path.abspath('confusion_matrix_low_corr.png')}")
plt.show()  # Display the plot
plt.close()

# Calculate metrics
accuracy_low = accuracy_score(y_test, y_pred_low)
precision_low = precision_score(y_test, y_pred_low)
recall_low = recall_score(y_test, y_pred_low)
f1_low = f1_score(y_test, y_pred_low)
tn, fp, fn, tp = cm_low.ravel()
specificity_low = tn / (tn + fp)
sensitivity_low = recall_low  # Sensitivity is same as recall

# Print metrics
print("\nMetrics for features with correlation < 0.3:")
print(f"Accuracy: {accuracy_low:.4f}")
print(f"Precision: {precision_low:.4f}")
print(f"Recall/Sensitivity: {recall_low:.4f}")
print(f"Specificity: {specificity_low:.4f}")
print(f"F1-Score: {f1_low:.4f}")

# ROC-AUC
print("Generating ROC curve plot (correlation < 0.3)...")
fpr_low, tpr_low, _ = roc_curve(y_test, y_prob_low)
roc_auc_low = auc(fpr_low, tpr_low)
plt.figure()
plt.plot(fpr_low, tpr_low, label=f'ROC curve (area = {roc_auc_low:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Correlation < 0.3)')
plt.legend(loc="lower right")
plt.savefig('roc_curve_low_corr.png')
print(f"Saved ROC curve to: {os.path.abspath('roc_curve_low_corr.png')}")
plt.show()  # Display the plot
plt.close()

print("Script completed. Check your working directory for saved PNG files.")