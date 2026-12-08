
# BREAST CANCER CLASSIFICATION USING ARTIFICIAL NEURAL NETWORK

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load Dataset
data = load_breast_cancer()
X = data.data
y = data.target

print("BREAST CANCER CLASSIFICATION PROJECT")
print("------------------------------------")
print("Dataset loaded successfully!")
print("Total Records:", X.shape[0])
print("Total Features:", X.shape[1])
print("Target Classes:", data.target_names)

# Create output directory
os.makedirs("Task5_Mini_Project", exist_ok=True)

# 2. Save Dataset
dataset_df = pd.DataFrame(X, columns=data.feature_names)
dataset_df["target"] = y
dataset_df.to_csv(
    "Task5_Mini_Project/breast_cancer_dataset.csv",
    index=False
)

# 3. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 4. Preprocess Data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Build ANN Model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# 6. Compile Model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nNeural Network Architecture:")
model.summary()

# 7. Train Model
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# 8. Evaluate Model
test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=0
)

# 9. Generate Predictions
probabilities = model.predict(X_test, verbose=0)
y_pred = (probabilities > 0.5).astype(int).flatten()

# 10. Calculate Evaluation Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nMODEL PERFORMANCE")
print("-----------------")
print("Test Loss:", round(test_loss, 4))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test, y_pred,
    target_names=data.target_names
))

# 11. Save Metrics
metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [accuracy, precision, recall, f1]
})

metrics_df.to_csv(
    "Task5_Mini_Project/model_metrics.csv",
    index=False
)

# 12. Plot Accuracy Graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.title("ANN Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "Task5_Mini_Project/accuracy_graph.png",
    dpi=300
)
plt.show()

# 13. Plot Loss Graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("ANN Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(
    "Task5_Mini_Project/loss_graph.png",
    dpi=300
)
plt.show()

# 14. Generate Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=data.target_names,
    yticklabels=data.target_names
)
plt.title("Breast Cancer ANN Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.savefig(
    "Task5_Mini_Project/confusion_matrix.png",
    dpi=300
)
plt.show()

# 15. Display 5 Predictions
print("\nACTUAL VS PREDICTED - 5 SAMPLES")
for i in range(5):
    actual = data.target_names[y_test[i]]
    predicted = data.target_names[y_pred[i]]
    result = "Correct" if y_test[i] == y_pred[i] else "Incorrect"

    print(
        f"Sample {i+1}: Actual={actual}, "
        f"Predicted={predicted}, Result={result}"
    )

# 16. Save All Predictions
prediction_df = pd.DataFrame({
    "Actual": [data.target_names[i] for i in y_test],
    "Predicted": [data.target_names[i] for i in y_pred],
    "Correct": y_test == y_pred
})

prediction_df.to_csv(
    "Task5_Mini_Project/predictions.csv",
    index=False
)

# 17. Save Trained Model
model.save("Task5_Mini_Project/breast_cancer_ann.keras")

print("\nAll project files saved successfully!")
print("Mini Project Completed Successfully!")
