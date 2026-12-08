# DEEP LEARNING FUNDAMENTALS

**InternNova – Week 5 AI Internship**

**Domain:** Artificial Intelligence  
**Topic:** Deep Learning and Neural Networks  
**Student Name:** Gullala Akshaya

---

## 1. What is Deep Learning?

Deep Learning is a part of Machine Learning that uses artificial neural networks to learn from large amounts of data. It helps computers identify patterns, understand information, and make predictions automatically.

**Examples:**
- Face recognition
- Voice assistants
- Self-driving cars
- Medical image analysis

## 2. AI vs Machine Learning vs Deep Learning

- **Artificial Intelligence (AI):** AI makes machines perform tasks that normally require human intelligence.
- **Machine Learning (ML):** ML is a part of AI that allows computers to learn from data without being explicitly programmed for every task.
- **Deep Learning (DL):** DL is a part of ML that uses multiple layers of neural networks to learn complex patterns.

## 3. What is an Artificial Neural Network (ANN)?

An Artificial Neural Network is a computing model inspired by the human brain. It consists of connected units called neurons that process information and produce outputs.

ANNs are used for classification, prediction, image recognition, and pattern detection.

## 4. What is a Neuron?

A neuron is the basic processing unit of an artificial neural network.

- It receives input values.
- It multiplies inputs with weights.
- It adds a bias.
- It applies an activation function.
- It produces an output.

## 5. Layers of a Neural Network

1. **Input Layer:** Receives input data and passes it to the network.
2. **Hidden Layer:** Processes information and learns patterns from the input data.
3. **Output Layer:** Produces the final prediction or result.

## 6. Weights and Bias

- **Weights:** Values that determine the importance of each input.
- **Bias:** An additional value added to the weighted sum to help the model make better predictions.

## 7. Activation Functions

Activation functions decide whether a neuron should be activated and help the network learn complex patterns.

Examples:
- **ReLU:** Converts negative values into zero and keeps positive values unchanged.
- **Sigmoid:** Converts values into a range between 0 and 1.
- **Softmax:** Converts output values into probabilities for multiple classes.

## 8. What is an Epoch?

An epoch is one complete pass of the entire training dataset through the neural network.

Training for multiple epochs helps the model improve its learning.

## 9. What is Loss?

Loss measures the difference between the actual output and the predicted output.

- Lower loss means predictions are closer to actual values.
- Higher loss means the model is making more errors.

## 10. What is an Optimizer?

An optimizer updates the weights and biases of a neural network to reduce the loss and improve model performance.

Example: Adam Optimizer and SGD (Stochastic Gradient Descent).

## 11. Basic Working Flow of a Neural Network

**Input → Neural Network → Prediction → Loss → Optimization → Improved Model**

1. Input data is given to the neural network.
2. The network processes the data through its layers.
3. It generates a prediction.
4. The predicted output is compared with the actual output.
5. Loss is calculated.
6. The optimizer updates weights and biases to reduce the loss.
7. The process repeats during training to improve the model.

## 12. Basic Neural Network Diagram

```text
       INPUT LAYER       HIDDEN LAYER       OUTPUT LAYER

          O  ------------ O
                         / \
          O  ------------ O  ------------ O
                         \ /
          O  ------------ O

       Input Data       Processing       Prediction
```

The input layer receives data, hidden layers learn patterns, and the output layer generates the final result.

## 13. Conclusion

Deep Learning is an important technology in Artificial Intelligence. Artificial Neural Networks learn patterns from data using neurons, layers, weights, biases, and activation functions. Concepts such as epochs, loss, and optimizers help improve model performance. Deep Learning is widely used in healthcare, image recognition, speech processing, and many real-world applications.
