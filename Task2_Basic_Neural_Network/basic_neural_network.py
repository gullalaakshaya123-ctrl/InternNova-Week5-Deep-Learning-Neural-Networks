
# Import required libraries
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# 1. Load the Breast Cancer Dataset
data = load_breast_cancer()

X = data.data
y = data.target

print("Dataset Loaded Successfully!")
print("Total Records:", X.shape[0])
print("Total Features:", X.shape[1])
print("Target Classes:", data.target_names)

# 2. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

# 3. Preprocess the data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Create the Artificial Neural Network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],)),
    tf.keras.layers.Dense(16, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# 5. Display Model Architecture
print("\nNeural Network Architecture:")
model.summary()

# 6. Compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 7. Train the model
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)

# 8. Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\nModel Evaluation Results")
print("Test Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# 9. Generate Predictions
predictions = model.predict(X_test[:5], verbose=0)
predicted_classes = (predictions > 0.5).astype(int).flatten()

print("\nSample Predictions:")
for i in range(5):
    actual = "Malignant" if y_test[i] == 0 else "Benign"
    predicted = "Malignant" if predicted_classes[i] == 0 else "Benign"
    print(f"Sample {i+1}: Actual = {actual}, Predicted = {predicted}")

# 10. Save the trained model
model.save("Task2_Basic_Neural_Network/breast_cancer_ann.keras")

print("\nModel saved successfully!")
