"""
FIXED Model Training Script - No input required
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

print("🚀 Starting FIXED Handwritten Digit Recognition Training")
print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

# Load data
print("📊 Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Preprocess
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)
y_train_cat = keras.utils.to_categorical(y_train, 10)
y_test_cat = keras.utils.to_categorical(y_test, 10)

print("✅ Data loaded and preprocessed successfully!")

# Build SIMPLE model (no input required)
print("🛠️ Building Simple CNN Model...")
model = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# Train model
print("🎯 Starting Training (10 epochs for quick results)...")
history = model.fit(
    x_train, y_train_cat,
    batch_size=128,
    epochs=10,  # Reduced for faster results
    validation_data=(x_test, y_test_cat),
    verbose=1
)

# Evaluate
test_loss, test_accuracy = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"🎉 Training Completed!")
print(f"📊 Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Save model
model.save('trained_mnist_model.h5')
print("💾 Model saved as 'trained_mnist_model.h5'")
print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")