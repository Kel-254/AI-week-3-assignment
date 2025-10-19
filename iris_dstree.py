# =============================================
# Task 1: Classical ML with Scikit-learn
# Dataset: Iris Species
# Goal:
#   - Preprocess data (handle missing values, encode labels)
#   - Train Decision Tree classifier
#   - Evaluate using accuracy, precision, and recall
#   - Visualize & Save confusion matrix + feature importances
# =============================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, classification_report, confusion_matrix

# ----------------------------
# 1. Load and inspect dataset
# ----------------------------
iris = load_iris(as_frame=True)
X = iris.data.copy()
y = iris.target.copy()
target_names = iris.target_names.tolist()

# Create DataFrame
y_named = y.map(lambda t: target_names[t])
df = pd.concat([X, y_named.rename('species')], axis=1)
print("First 5 rows of the dataset:")
print(df.head(), "\n")

# ----------------------------
# 2. Handle missing values
# ----------------------------
print("Missing values per column:")
print(df.isnull().sum(), "\n")

imputer = SimpleImputer(strategy='mean')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# ----------------------------
# 3. Encode labels
# ----------------------------
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y_named)

# ----------------------------
# 4. Train/test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_imputed, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
)

# ----------------------------
# 5. Train Decision Tree model
# ----------------------------
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# ----------------------------
# 6. Evaluate model
# ----------------------------
y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)

print("=== Model Evaluation ===")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}\n")

print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_, zero_division=0))

# ----------------------------
# 7. Confusion Matrix
# ----------------------------
conf_mat = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(conf_mat, index=label_encoder.classes_, columns=label_encoder.classes_)

print("Confusion Matrix:")
print(cm_df, "\n")

# --- Plot Confusion Matrix ---
plt.figure(figsize=(6, 5))
sns.heatmap(cm_df, annot=True, cmap="Blues", fmt="d")
plt.title("Decision Tree - Confusion Matrix")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()

# Create folder for saving plots
os.makedirs("plots", exist_ok=True)
cm_path = os.path.join("plots", "confusion_matrix.png")
plt.savefig(cm_path)
print(f"✅ Confusion matrix saved to: {cm_path}")
plt.show()

# ----------------------------
# 8. Feature Importance Visualization
# ----------------------------
importances = clf.feature_importances_
feature_names = X.columns
fi_df = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values(by="Importance", ascending=False)

print("Feature Importances:")
print(fi_df, "\n")

# --- Plot Feature Importances ---
plt.figure(figsize=(7, 5))
sns.barplot(x="Importance", y="Feature", data=fi_df, palette="viridis")
plt.title("Feature Importance - Decision Tree")
plt.xlabel("Relative Importance")
plt.ylabel("Feature")
plt.tight_layout()

fi_path = os.path.join("plots", "feature_importance.png")
plt.savefig(fi_path)
print(f"✅ Feature importance chart saved to: {fi_path}")
plt.show()
