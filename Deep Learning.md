# Deep Learning Notes

> My complete beginner-to-intermediate notes.

---

# Table of Contents

1. What is Deep Learning?
2. Artificial Neuron
3. Weights
4. Bias
5. Activation Functions
6. Forward Propagation
7. Loss Function
8. Backpropagation
9. Gradient Descent
10. Learning Rate
11. Optimizers (SGD & Adam)
12. Hidden Layers
13. CNN (Convolutional Neural Networks)
14. Convolution
15. Filters (Kernels)
16. ReLU in CNN
17. Pooling
18. Stride
19. Padding
20. Flatten
21. Dense Layer
22. Softmax Output
23. Overfitting
24. Full Training Pipeline
25. Simple Neural Network Code
26. CNN Code (MNIST)
27. Summary

---

# 1. What is Deep Learning?

## Definition

Deep Learning is a branch of Machine Learning that uses **multiple layers of artificial neurons** to learn patterns from data.

Examples:

- Image Recognition
- Face Detection
- Speech Recognition
- ChatGPT
- Self-driving Cars

---

## Why?

Instead of manually writing rules,

```
IF image has ears
AND whiskers
THEN cat
```

the model learns the rules automatically.

---

# 2. Artificial Neuron

A neuron is the smallest unit of a neural network.

It receives inputs, performs calculations, and produces an output.

---

## Math

```
z = (x1*w1 + x2*w2 + ... + xn*wn) + b
```

Output:

```
a = activation(z)
```

---

## Example

Inputs:

```
ears = 1
whiskers = 1
```

Weights:

```
0.6
0.8
```

Bias:

```
0.2
```

Calculation:

```
1×0.6 + 1×0.8 + 0.2

= 1.6
```

Then activation is applied.

---

# 3. Weights

## Definition

Weights decide **how important** each input is.

Large weight

→ important

Small weight

→ less important

---

Example

```
ears weight = 0.2

whiskers weight = 2.5
```

The network believes whiskers are much more useful.

---

# 4. Bias

## Definition

Bias shifts the neuron's output before activation.

Think of bias as an extra adjustment.

---

Math

```
z = Σ(x*w) + b
```

---

Example

Without bias:

```
1.8
```

Bias:

```
+0.5
```

Final:

```
2.3
```

---

Why?

Bias helps the neuron activate even when inputs alone aren't enough.

---

# 5. Activation Functions

Activation functions decide what information should continue to the next layer.

Without activation:

The whole network becomes one big linear equation.

---

## ReLU

Formula

```
ReLU(x)=max(0,x)
```

Examples

```
-3 → 0

5 → 5

0 → 0
```

Why?

Removes negative values.

Fast.

Used in hidden layers.

---

## Sigmoid

Formula

```
1/(1+e^-x)
```

Output

```
0 to 1
```

Examples

```
Very negative → near 0

0 → 0.5

Very positive → near 1
```

Why?

Binary classification.

---

## Softmax

Formula

```
Probability for every class.
```

Example

```
Cat = 0.80

Dog = 0.15

Rabbit = 0.05
```

Total

```
1.0
```

Used for multi-class classification.

---

# 6. Forward Propagation

Definition

Forward propagation is the process of making a prediction.

---

Flow

```
Input

↓

Weights

↓

Bias

↓

Activation

↓

Output
```

---

Example

```
Input

↓

Prediction = Cat
```

---

# 7. Loss Function

Definition

Measures how wrong the prediction is.

---

Example

Actual

```
Cat
```

Prediction

```
Dog
```

Large loss.

---

Small loss

↓

Good model.

---

# 8. Backpropagation

Definition

Backpropagation sends the error backward through the network to determine how each weight contributed to the mistake.

---

Idea

```
Prediction

↓

Loss

↓

Backpropagation

↓

Find responsible weights
```

---

Why?

Without backpropagation the model never improves.

---

# 9. Gradient Descent

Definition

Updates weights to reduce loss.

---

Formula

```
New Weight

=

Old Weight

-

Learning Rate × Gradient
```

---

Example

Old

```
0.8
```

Gradient

```
0.2
```

Learning Rate

```
0.1
```

New

```
0.8 - 0.02

=

0.78
```

---

# 10. Learning Rate

Definition

Controls how much weights change each update.

---

Small

```
Slow learning
```

Large

```
Fast but unstable
```

---

Analogy

Learning Rate = Step Size

---

# 11. Optimizers

## SGD

Updates weights directly using gradients.

Simple but slower.

---

## Adam

Combines

- Momentum
- Adaptive Learning Rates

Advantages

- Faster
- Stable
- Most commonly used

Example

```python
optimizer="adam"
```

---

# 12. Hidden Layers

Definition

Hidden layers learn features from inputs.

Example

Input

↓

Hidden Layer

↓

Output

Instead of directly predicting,

the network first learns useful representations.

---

# 13. CNN

CNN

=

Convolutional Neural Network

Used mainly for images.

---

Why?

Images contain spatial relationships.

Pixels near each other matter.

CNN preserves those relationships.

---

# 14. Convolution

Definition

Slides filters across an image.

Finds useful patterns.

---

Example

```
Edges

Corners

Textures
```

---

# 15. Filters (Kernels)

Definition

Small matrices that detect features.

---

Example

Filter

↓

Edge Detection

Later layers

↓

Eyes

↓

Face

↓

Cat

---

# 16. ReLU in CNN

Applied after convolution.

Purpose

- Remove negative activations
- Keep useful signals

---

# 17. Pooling

Definition

Reduces feature map size.

---

Max Pooling Example

```
1 5

2 3

↓

5
```

---

Benefits

- Faster
- Less memory
- Keeps important features

---

# 18. Stride

Definition

How many pixels the filter moves each step.

Stride 1

Detailed scan.

Stride 2

Faster scan.

---

# 19. Padding

Definition

Adds borders around an image.

Purpose

- Preserve edge information
- Prevent feature maps from shrinking too quickly

---

# 20. Flatten

Converts

```
2D

↓

1D
```

Before entering dense layers.

---

# 21. Dense Layer

Fully connected layer.

Combines extracted features to make the final decision.

---

# 22. Softmax Output

Example

```
Cat

0.92

Dog

0.05

Rabbit

0.03
```

Highest probability wins.

---

# 23. Overfitting

Definition

Model memorizes training data instead of learning general patterns.

---

Symptoms

Training Accuracy

```
99%
```

Testing Accuracy

```
60%
```

---

Solutions

- More data
- Dropout
- Regularization
- Data Augmentation
- Early Stopping

---

# 24. Full Training Pipeline

```
Input

↓

Forward Propagation

↓

Prediction

↓

Loss

↓

Backpropagation

↓

Gradient

↓

Optimizer

↓

Update Weights

↓

Repeat
```

---

# 25. Simple Neural Network Code

```python
import numpy as np

X = np.array([[1,1],[1,0],[0,1],[0,0]])
y = np.array([[1],[0],[0],[0]])

weights = np.random.rand(2,1)
bias = np.random.rand(1)

def sigmoid(x):
    return 1/(1+np.exp(-x))

for i in range(10000):

    z = X.dot(weights) + bias

    output = sigmoid(z)

    error = y - output

    adjustment = error * output * (1-output)

    weights += X.T.dot(adjustment) * 0.1

    bias += np.sum(adjustment) * 0.1

print(output)
```

---

# 26. CNN Code (MNIST)

```python
import tensorflow as tf
from tensorflow.keras import layers, models

(x_train,y_train),(x_test,y_test)=tf.keras.datasets.mnist.load_data()

x_train=x_train/255.0
x_test=x_test/255.0

x_train=x_train.reshape(-1,28,28,1)
x_test=x_test.reshape(-1,28,28,1)

model=models.Sequential([

layers.Conv2D(32,(3,3),activation="relu",input_shape=(28,28,1)),

layers.MaxPooling2D((2,2)),

layers.Conv2D(64,(3,3),activation="relu"),

layers.MaxPooling2D((2,2)),

layers.Flatten(),

layers.Dense(64,activation="relu"),

layers.Dense(10,activation="softmax")

])

model.compile(

optimizer="adam",

loss="sparse_categorical_crossentropy",

metrics=["accuracy"]

)

model.fit(x_train,y_train,epochs=5)

model.evaluate(x_test,y_test)
```

---

# 27. Final Summary

Deep Learning Flow

```
Input

↓

Weights

↓

Bias

↓

Activation

↓

Prediction

↓

Loss

↓

Backpropagation

↓

Gradient

↓

Optimizer

↓

Weight Update

↓

Repeat
```

CNN Flow

```
Image

↓

Convolution

↓

ReLU

↓

Pooling

↓

Convolution

↓

Pooling

↓

Flatten

↓

Dense

↓

Softmax

↓

Prediction
```

---

# Key One-Line Definitions

- **Neuron** → Basic computation unit.
- **Weight** → Importance of an input.
- **Bias** → Extra adjustment before activation.
- **Activation Function** → Adds non-linearity and decides what signal continues.
- **Forward Propagation** → Makes a prediction.
- **Loss Function** → Measures prediction error.
- **Backpropagation** → Computes how each weight contributed to the error.
- **Gradient Descent** → Updates weights to reduce loss.
- **Learning Rate** → Controls update size.
- **Optimizer** → Applies weight updates using gradients.
- **CNN** → Neural network specialized for images.
- **Filter** → Detects local patterns.
- **Pooling** → Reduces feature-map size while keeping important information.
- **Stride** → Step size of the filter.
- **Padding** → Preserves border information.
- **Flatten** → Converts feature maps into a vector.
- **Dense Layer** → Combines learned features for prediction.
- **Softmax** → Converts scores into class probabilities.
- **Overfitting** → Memorizing training data instead of learning general patterns.

---

# Congratulations 🎉

You now understand the core concepts behind modern deep learning:

- Neural Networks
- CNNs
- Training Process
- Backpropagation
- Optimizers
- Overfitting
- Basic TensorFlow CNN implementation

This is a strong foundation for moving on to advanced topics such as transfer learning, object detection, and transformers.
