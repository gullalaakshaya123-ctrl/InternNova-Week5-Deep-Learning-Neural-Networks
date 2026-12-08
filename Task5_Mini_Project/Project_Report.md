# BREAST CANCER CLASSIFICATION USING ARTIFICIAL NEURAL NETWORK

## 1. Problem Statement

The main objective of this project is to classify breast cancer tumors into two categories: Malignant and Benign using an Artificial Neural Network (ANN). The project demonstrates how Deep Learning can be applied to medical data classification.

## 2. Dataset Description

The Breast Cancer Wisconsin dataset from Scikit-learn was used. It contains 569 records and 30 numerical features describing cell characteristics. The target contains two classes: Malignant and Benign.

## 3. Data Preprocessing

- Loaded the dataset using Scikit-learn.
- Separated input features and target labels.
- Divided the dataset into 80% training and 20% testing data.
- Applied StandardScaler to normalize the input features.

## 4. Neural Network Architecture

The Artificial Neural Network was developed using TensorFlow and Keras.

- Input Layer: 30 features
- Hidden Layer 1: 16 neurons with ReLU activation
- Hidden Layer 2: 8 neurons with ReLU activation
- Output Layer: 1 neuron with Sigmoid activation

The model was compiled using the Adam optimizer and Binary Crossentropy loss function.

## 5. Model Training

The model was trained for 30 epochs with a batch size of 16. Training and validation accuracy and loss were recorded to understand the learning performance.

## 6. Results

The model achieved approximately 97.37% test accuracy, correctly classifying 111 out of 114 test samples.

The confusion matrix showed:
- 41 correctly classified malignant samples.
- 70 correctly classified benign samples.
- 1 malignant sample incorrectly classified as benign.
- 2 benign samples incorrectly classified as malignant.

## 7. Model Evaluation

Accuracy, Precision, Recall, and F1-score were calculated. Training graphs and the confusion matrix were generated to evaluate model performance. Five sample predictions were also displayed.

## 8. Limitations

- The model uses a limited dataset.
- Performance may vary on different datasets.
- Incorrect predictions are possible.
- The model is intended for educational purposes and not for actual medical diagnosis.

## 9. Future Improvements

- Train with larger and more diverse datasets.
- Experiment with different neural network architectures.
- Apply hyperparameter tuning.
- Improve model generalization.

## 10. Conclusion

The Breast Cancer Classification project successfully demonstrates the use of Artificial Neural Networks for binary classification. The model learned patterns from the dataset and achieved approximately 97.37% test accuracy. Training graphs, predictions, and the confusion matrix helped evaluate its performance. This project provided practical understanding of Deep Learning, neural network training, and model evaluation.
