<!-- Diabetes Prediction using Artificial Neural Network (ANN) -->
<!-- Project Overview -->

This project demonstrates how to build a Diabetes Prediction System using TensorFlow, Keras, and Artificial Neural Networks (ANN).

The model predicts whether a person is diabetic or non-diabetic based on medical attributes such as glucose level, blood pressure, insulin, BMI, and age.

<!-- Technologies Used -->
Python
TensorFlow
Keras
NumPy
Pandas
Matplotlib
Scikit-learn
Dataset Information

The dataset contains medical diagnostic measurements of patients.

<!-- Input Features -->
Feature	Description
Pregnancies	Number of pregnancies
Glucose	Glucose level
BloodPressure	Blood pressure value
SkinThickness	Skin fold thickness
Insulin	Insulin level
BMI	Body Mass Index
DiabetesPedigreeFunction	Diabetes history function
Age	Age of patient
Target Variable
Value	Meaning
0	Non-Diabetic
1	Diabetic

<!-- Project Workflow -->
<!-- 1. Import Libraries -->
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt

Libraries are imported for:

Data processing
Neural network modeling
Visualization
<!-- 2. Load Dataset -->
df = pd.read_csv("diabetes.csv")

The diabetes dataset is loaded using Pandas.

<!-- 3. Data Preprocessing -->
Separate Features and Labels
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X contains input features
y contains target labels
Train-Test Split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

Dataset is divided into:

80% Training Data
20% Testing Data
Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

Feature scaling improves model performance.

<!-- 4. Model Architecture -->
model = keras.Sequential([
    keras.layers.Dense(12, input_shape=(8,), activation='relu'),
    keras.layers.Dense(8, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])
Layers Explanation
Layer	Description
Dense(12)	Hidden layer with 12 neurons
Dense(8)	Second hidden layer
Dense(1)	Output layer
Sigmoid	Binary classification activation
<!-- 5. Model Compilation -->
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)
Compilation Components
Component	Purpose
Adam	Optimizer
Binary Crossentropy	Loss function
Accuracy	Evaluation metric
<!-- 6. Training the Model -->
model.fit(
    X_train,
    y_train,
    epochs=100
)

The model learns patterns from the training dataset.

<!-- 7. Model Evaluation -->
loss, accuracy = model.evaluate(X_test, y_test)

The trained model is evaluated on unseen test data.

<!-- 8. Prediction -->
prediction = model.predict(X_test)

The model predicts whether a patient is diabetic or non-diabetic.

Applications
Medical diagnosis systems
Healthcare prediction tools
Hospital management systems
Early disease detection
Advantages of ANN
Learns complex patterns
Good prediction accuracy
Automatic feature learning
Handles nonlinear data effectively
Conclusion

This project successfully builds a Diabetes Prediction System using an Artificial Neural Network (ANN). 
The model uses medical data to predict diabetes with good accuracy and demonstrates the practical application of deep learning in healthcare systems.