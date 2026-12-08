# MODEL EVALUATION AND PREDICTION

## Evaluation Results

The Artificial Neural Network was evaluated using the test dataset containing 114 samples. The model correctly classified 110 samples and achieved approximately 96.49% test accuracy.

## Confusion Matrix Analysis

- True Positive (Malignant): 41
- True Negative (Benign): 69
- Incorrectly predicted malignant as benign: 1
- Incorrectly predicted benign as malignant: 3

## Actual vs Predicted Results

The model generated predictions for the test dataset. Five sample predictions were displayed and compared with their actual classes. The complete prediction results were saved in a CSV file.

## Incorrect Predictions

The model incorrectly classified four samples. One malignant case was predicted as benign, and three benign cases were predicted as malignant. These errors may occur because some medical features have similar patterns across the two classes.

## Conclusion

The ANN model achieved good classification performance with 96.49% test accuracy. The confusion matrix helped identify correct and incorrect predictions. The model demonstrates the usefulness of neural networks for medical data classification. However, it should not be used as a replacement for professional medical diagnosis.
