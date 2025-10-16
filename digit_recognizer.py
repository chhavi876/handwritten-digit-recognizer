

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os

class DigitRecognizer:
    def __init__(self):
        self.model = None
        self.history = None
        
    def load_data(self):
        """Load and return MNIST dataset"""
        print("Loading MNIST dataset...")
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        
        print(f"Training data shape: {x_train.shape}")
        print(f"Test data shape: {x_test.shape}")
        
        return (x_train, y_train), (x_test, y_test)
    
    def preprocess_data(self, x_train, x_test, y_train, y_test):
        """Preprocess the data for training"""
        # Normalize pixel values
        x_train = x_train.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0
        
        # Reshape for CNN
        x_train = x_train.reshape(x_train.shape[0], 28, 28, 1)
        x_test = x_test.reshape(x_test.shape[0], 28, 28, 1)
        
        # Convert labels to categorical
        y_train_cat = keras.utils.to_categorical(y_train, 10)
        y_test_cat = keras.utils.to_categorical(y_test, 10)
        
        return x_train, x_test, y_train_cat, y_test_cat
    
    def build_model(self):
        """Build the CNN model architecture"""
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
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train_model(self, x_train, y_train, x_test, y_test, epochs=50):
        """Train the CNN model"""
        callbacks = [
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.2)
        ]
        
        self.history = self.model.fit(
            x_train, y_train,
            batch_size=128,
            epochs=epochs,
            validation_data=(x_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
    
    def evaluate_model(self, x_test, y_test):
        """Evaluate the trained model"""
        test_loss, test_accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        print(f"Test Accuracy: {test_accuracy:.4f}")
        print(f"Test Loss: {test_loss:.4f}")
        return test_accuracy, test_loss
    
    def plot_training_history(self):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Accuracy plot
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        
        # Loss plot
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.show()
    
    def save_model(self, filepath='mnist_cnn_model.h5'):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"Model saved as {filepath}")
    
    def load_model(self, filepath='mnist_cnn_model.h5'):
        """Load a pre-trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")

def main():
    """Main function to run the digit recognition pipeline"""
    print("🚀 Starting Handwritten Digit Recognition Project")
    
    # Initialize recognizer
    recognizer = DigitRecognizer()
    
    # Load data
    (x_train, y_train), (x_test, y_test) = recognizer.load_data()
    
    # Preprocess data
    x_train, x_test, y_train_cat, y_test_cat = recognizer.preprocess_data(
        x_train, x_test, y_train, y_test
    )
    
    # Build model
    recognizer.model = recognizer.build_model()
    recognizer.model.summary()
    
    # Train model
    recognizer.train_model(x_train, y_train_cat, x_test, y_test_cat, epochs=30)
    
    # Evaluate model
    test_accuracy, test_loss = recognizer.evaluate_model(x_test, y_test_cat)
    
    # Plot training history
    recognizer.plot_training_history()
    
    # Make predictions
    y_pred = recognizer.model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Print classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_classes))
    
    # Plot confusion matrix
    recognizer.plot_confusion_matrix(y_test, y_pred_classes)
    
    # Save model
    recognizer.save_model()
    
    print(f"\n🎉 Project completed! Final Test Accuracy: {test_accuracy:.4f}")

if __name__ == "__main__":
    main()