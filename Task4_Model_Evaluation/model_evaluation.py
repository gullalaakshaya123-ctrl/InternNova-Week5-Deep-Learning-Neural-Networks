
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Dataset
data = load_breast_cancer()
X = data.data
y = data.target

print("Dataset Loaded Successfully!")

# 2. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Preprocess Data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Build Neural Network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# 5. Compile Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 6. Train Model
print("\nTraining Neural Network...")
model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# 7. Evaluate Model
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\nMODEL EVALUATION RESULTS")
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

# 8. Generate Predictions
probabilities = model.predict(X_test, verbose=0)
y_pred = (probabilities > 0.5).astype(int).flatten()

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# 9. Display 5 Actual vs Predicted Examples
print("\nACTUAL VS PREDICTED RESULTS")

for i in range(5):
    actual = data.target_names[y_test[i]]
    predicted = data.target_names[y_pred[i]]
    status = "Correct" if y_test[i] == y_pred[i] else "Incorrect"

    print(
        f"Sample {i+1}: Actual = {actual}, "
        f"Predicted = {predicted}, Result = {status}"
    )

# 10. Create Output Folder
os.makedirs("Task4_Model_Evaluation", exist_ok=True)

# 11. Save Prediction Results
results = pd.DataFrame({
    "Actual": [data.target_names[i] for i in y_test],
    "Predicted": [data.target_names[i] for i in y_pred],
    "Correct": y_test == y_pred
})

results.to_csv(
    "Task4_Model_Evaluation/prediction_results.csv",
    index=False
)

# 12. Generate Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=data.target_names,
    yticklabels=data.target_names
)

plt.title("ANN Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    "Task4_Model_Evaluation/confusion_matrix.png",
    dpi=300
)
plt.show()

print("\nConfusion Matrix saved successfully!")
print("Prediction results saved successfully!")
print("\nTask 4 Evaluation Completed!")
