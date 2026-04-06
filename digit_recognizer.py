# digit_recognizer.py
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the MNIST dataset (handwritten digits)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# 2. Normalize pixel values (0 to 1 instead of 0 to 255)
x_train = x_train / 255.0
x_test = x_test / 255.0

# 3. Build a simple neural network
model = keras.Sequential([
keras.layers.Flatten(input_shape=(28, 28)), # flatten 28x28 image to 1D
keras.layers.Dense(128, activation='relu'), # hidden layer
keras.layers.Dense(10, activation='softmax') # output layer (10 digits)
])

# 4. Compile the model
model.compile(optimizer='adam',
loss='sparse_categorical_crossentropy',
metrics=['accuracy'])

# 5. Train the model
print("Training model...")
model.fit(x_train, y_train, epochs=5)

# 6. Evaluate on test data
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\nTest accuracy: {test_acc:.4f}")

# 7. Make a prediction on first 5 test images
predictions = model.predict(x_test[:5])

# 8. Show results
for i in range(5):
    plt.imshow(x_test[i], cmap='gray')
    plt.title(f"Predicted: {np.argmax(predictions[i])} | Actual: {y_test[i]}")
    plt.show() # This will pop up 5 images one by one