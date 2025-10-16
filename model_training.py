"""
Model Training Script for Handwritten Digit Recognition
Author: [Your Name]
Date: [Current Date]
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

print("🚀 Starting Advanced Model Training for Handwritten Digit Recognition")
print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

def load_and_preprocess_data():
    """Load and preprocess the MNIST dataset"""
    print("\n📊 Loading MNIST dataset...")
    
    # Load MNIST dataset
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    
    print(f"Original data shapes:")
    print(f"x_train: {x_train.shape}, y_train: {y_train.shape}")
    print(f"x_test: {x_test.shape}, y_test: {y_test.shape}")
    
    # Normalize pixel values to [0, 1]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Reshape data for CNN (add channel dimension)
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    # Convert labels to categorical one-hot encoding
    y_train_cat = keras.utils.to_categorical(y_train, 10)
    y_test_cat = keras.utils.to_categorical(y_test, 10)
    
    print(f"\nAfter preprocessing:")
    print(f"x_train: {x_train.shape}, y_train_cat: {y_train_cat.shape}")
    print(f"x_test: {x_test.shape}, y_test_cat: {y_test_cat.shape}")
    
    return (x_train, y_train_cat), (x_test, y_test_cat), (y_train, y_test)

def create_advanced_cnn_model():
    """Create an advanced CNN model with batch normalization and dropout"""
    print("\n🛠️ Building Advanced CNN Model...")
    
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', 
                     input_shape=(28, 28, 1)),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Dropout(0.25),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(10, activation='softmax')
    ])
    
    return model

def create_simple_cnn_model():
    """Create a simpler CNN model for faster training"""
    print("\n🛠️ Building Simple CNN Model...")
    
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
    
    return model

def compile_model(model, learning_rate=0.001):
    """Compile the model with specified optimizer and metrics"""
    print("\n⚙️ Compiling model...")
    
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def setup_callbacks():
    """Setup training callbacks for better performance"""
    print("\n🔧 Setting up training callbacks...")
    
    # Create logs directory for TensorBoard
    log_dir = "logs/fit/" + datetime.now().strftime("%Y%m%d-%H%M%S")
    
    callbacks = [
        # Early stopping to prevent overfitting
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate when validation loss plateaus
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=0.00001,
            verbose=1
        ),
        
        # Save the best model during training
        keras.callbacks.ModelCheckpoint(
            'best_model.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        # TensorBoard for visualization (optional)
        # keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1)
    ]
    
    return callbacks

def plot_training_history(history):
    """Plot training history for accuracy and loss"""
    print("\n📈 Plotting training history...")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot loss
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_dataset(y_train, y_test):
    """Analyze and display dataset statistics"""
    print("\n📋 Dataset Analysis:")
    
    # Calculate class distribution
    train_unique, train_counts = np.unique(y_train, return_counts=True)
    test_unique, test_counts = np.unique(y_test, return_counts=True)
    
    print("Training set distribution:")
    for digit, count in zip(train_unique, train_counts):
        print(f"  Digit {digit}: {count} samples ({count/len(y_train)*100:.1f}%)")
    
    print("\nTest set distribution:")
    for digit, count in zip(test_unique, test_counts):
        print(f"  Digit {digit}: {count} samples ({count/len(y_test)*100:.1f}%)")
    
    # Plot class distribution
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.bar(train_unique, train_counts, color='skyblue', alpha=0.7)
    plt.title('Training Set - Class Distribution', fontweight='bold')
    plt.xlabel('Digit')
    plt.ylabel('Number of Samples')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.bar(test_unique, test_counts, color='lightcoral', alpha=0.7)
    plt.title('Test Set - Class Distribution', fontweight='bold')
    plt.xlabel('Digit')
    plt.ylabel('Number of Samples')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dataset_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main training function"""
    try:
        # Load and preprocess data
        (x_train, y_train_cat), (x_test, y_test_cat), (y_train_orig, y_test_orig) = load_and_preprocess_data()
        
        # Analyze dataset
        analyze_dataset(y_train_orig, y_test_orig)
        
        # Choose model type (simple or advanced)
        model_type = input("\nChoose model type (1 for Simple, 2 for Advanced): ").strip()
        
        if model_type == "2":
            model = create_advanced_cnn_model()
            model_name = "Advanced CNN"
            epochs = 50
        else:
            model = create_simple_cnn_model()
            model_name = "Simple CNN"
            epochs = 30
        
        # Display model architecture
        print(f"\n📐 {model_name} Architecture:")
        model.summary()
        
        # Compile model
        model = compile_model(model)
        
        # Setup callbacks
        callbacks = setup_callbacks()
        
        # Train model
        print(f"\n🎯 Starting Model Training ({model_name})...")
        print(f"Training for maximum {epochs} epochs")
        
        history = model.fit(
            x_train, y_train_cat,
            batch_size=128,
            epochs=epochs,
            validation_data=(x_test, y_test_cat),
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        # Plot training history
        plot_training_history(history)
        
        # Evaluate model
        print("\n📊 Evaluating Model Performance...")
        train_loss, train_accuracy = model.evaluate(x_train, y_train_cat, verbose=0)
        test_loss, test_accuracy = model.evaluate(x_test, y_test_cat, verbose=0)
        
        print(f"\n🎯 Final Results:")
        print(f"   Training Accuracy: {train_accuracy:.4f}")
        print(f"   Training Loss: {train_loss:.4f}")
        print(f"   Test Accuracy: {test_accuracy:.4f}")
        print(f"   Test Loss: {test_loss:.4f}")
        
        # Save the final model
        model.save('trained_mnist_model.h5')
        print(f"\n💾 Model saved as 'trained_mnist_model.h5'")
        
        # Save the best model (from checkpoint)
        if os.path.exists('best_model.h5'):
            best_model = keras.models.load_model('best_model.h5')
            best_test_loss, best_test_accuracy = best_model.evaluate(x_test, y_test_cat, verbose=0)
            print(f"🏆 Best Model (from checkpoint):")
            print(f"   Test Accuracy: {best_test_accuracy:.4f}")
            print(f"   Test Loss: {best_test_loss:.4f}")
        
        print(f"\n✅ Training completed successfully!")
        print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Display final message
        print("\n" + "="*50)
        print("🎉 HANDWRITTEN DIGIT RECOGNITION TRAINING COMPLETE!")
        print("="*50)
        print(f"Model: {model_name}")
        print(f"Final Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
        print("Next step: Run 'python model_testing.py' to test the model")
        print("="*50)
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        print("Please check your installation and try again.")

if __name__ == "__main__":
    main()