"""
Model Testing Script for Handwritten Digit Recognition
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def test_model(model_path='mnist_cnn_model.h5'):
    """Test the trained model and generate comprehensive reports"""
    
    print(f"🧪 Loading model from {model_path}...")
    model = keras.models.load_model(model_path)
    
    # Load test data
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    # Preprocess
    x_test = x_test.astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    # Evaluate
    test_loss, test_accuracy = model.evaluate(x_test, 
        keras.utils.to_categorical(y_test, 10), verbose=0)
    
    print(f"📊 Model Evaluation Results:")
    print(f"   Test Accuracy: {test_accuracy:.4f}")
    print(f"   Test Loss: {test_loss:.4f}")
    
    # Predictions
    y_pred = model.predict(x_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    
    # Classification Report
    print("\n📈 Classification Report:")
    print(classification_report(y_test, y_pred_classes))
    
    # Confusion Matrix
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(y_test, y_pred_classes)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix - Handwritten Digit Recognition')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()
    
    # Sample predictions visualization
    plot_sample_predictions(x_test, y_test, y_pred_classes)
    
    return test_accuracy

def plot_sample_predictions(x_test, y_test, y_pred, num_samples=15):
    """Plot sample predictions with true and predicted labels"""
    
    plt.figure(figsize=(15, 10))
    for i in range(num_samples):
        plt.subplot(3, 5, i + 1)
        plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
        
        # Color coding
        color = 'green' if y_pred[i] == y_test[i] else 'red'
        plt.title(f'True: {y_test[i]}\nPred: {y_pred[i]}', color=color)
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('sample_predictions.png')
    plt.show()

def main():
    """Main testing function"""
    print("🔬 Starting Model Testing...")
    
    try:
        accuracy = test_model('trained_mnist_model.h5')
        print(f"\n✅ Testing completed! Final Accuracy: {accuracy:.4f}")
        
    except FileNotFoundError:
        print("❌ Model file not found. Please train the model first.")
        print("   Run: python model_training.py")

if __name__ == "__main__":
    main()