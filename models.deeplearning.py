# =============================================
# Task 2: Deep Learning with TensorFlow
# Dataset: MNIST Handwritten Digits
# Goal:
#   - Build a CNN classifier
#   - Achieve >95% test accuracy
#   - Visualize 5 sample predictions
# =============================================

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

# ----------------------------
# 1. Load and preprocess dataset
# ----------------------------
print("Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension (28x28x1)
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# One-hot encode labels
y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)

print(f"Training samples: {x_train.shape}, Test samples: {x_test.shape}\n")

# ----------------------------
# 2. Define CNN architecture
# ----------------------------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])

model.summary()

# ----------------------------
# 3. Compile and train
# ----------------------------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\nTraining CNN model...\n")
history = model.fit(
    x_train, y_train_cat,
    epochs=5,
    batch_size=128,
    validation_split=0.1,
    verbose=2
)

# ----------------------------
# 4. Evaluate model
# ----------------------------
test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"\n✅ Test Accuracy: {test_acc * 100:.2f}%")

# ----------------------------
# 5. Save model
# ----------------------------
os.makedirs("models", exist_ok=True)
model.save("models/mnist_cnn_model.h5")
print("✅ Model saved to: models/mnist_cnn_model.h5\n")

# ----------------------------
# 6. Visualize predictions
# ----------------------------
num_samples = 5
indices = np.random.choice(len(x_test), num_samples, replace=False)
sample_images = x_test[indices]
sample_labels = y_test[indices]
pred_probs = model.predict(sample_images)
pred_labels = np.argmax(pred_probs, axis=1)

plt.figure(figsize=(10, 3))
for i in range(num_samples):
    plt.subplot(1, num_samples, i + 1)
    plt.imshow(sample_images[i].reshape(28, 28), cmap='gray')
    plt.title(f"Pred: {pred_labels[i]}\nTrue: {sample_labels[i]}")
    plt.axis('off')
plt.tight_layout()

# Save plot
os.makedirs("plots", exist_ok=True)
plot_path = os.path.join("plots", "mnist_predictions.png")
plt.savefig(plot_path)
print(f"✅ Predictions visualization saved to: {plot_path}")
plt.show()
