import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load CIFAR-10 Dataset
# -----------------------------
(train_images, _), (test_images, _) = keras.datasets.cifar10.load_data()

# Normalize
train_images = train_images.astype("float32") / 255.0
test_images = test_images.astype("float32") / 255.0

print("Train shape:", train_images.shape)
print("Test shape:", test_images.shape)

# -----------------------------
# Step 2: Create Low-Resolution Images
# -----------------------------
def downscale(img, scale=2):
    low_res = tf.image.resize(img, (img.shape[0]//scale, img.shape[1]//scale))
    low_res_up = tf.image.resize(low_res, (img.shape[0], img.shape[1]))
    return low_res_up

low_res_example = downscale(train_images[0])

# Show example
plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.title("Original")
plt.imshow(train_images[0])
plt.axis('off')
plt.subplot(1,2,2)
plt.title("Pixelated")
plt.imshow(low_res_example)
plt.axis('off')
plt.show(block=True)

# -----------------------------
# Step 3: Build Simple EDSR-like Model
# -----------------------------
def edsr(scale=2, num_res_blocks=4):
    inputs = layers.Input(shape=(32,32,3))
    x = layers.Conv2D(64, 3, padding="same")(inputs)
    
    # Residual blocks
    for _ in range(num_res_blocks):
        res = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
        res = layers.Conv2D(64, 3, padding="same")(res)
        x = layers.Add()([x, res])
    
    # Upsample
    x = layers.Conv2D(64 * (scale ** 2), 3, padding="same")(x)
    x = tf.nn.depth_to_space(x, scale)
    outputs = layers.Conv2D(3, 3, padding="same")(x)
    
    return keras.Model(inputs, outputs)

model = edsr()
model.summary()

# -----------------------------
# Step 4: Test the Model (Random Weights)
# -----------------------------
low_res_batch = tf.expand_dims(low_res_example, axis=0)
sr_image = model(low_res_batch)

plt.figure(figsize=(12,4))
plt.subplot(1,3,1)
plt.title("Low-Res")
plt.imshow(low_res_example)
plt.axis('off')
plt.subplot(1,3,2)
plt.title("Super-Res")
plt.imshow(sr_image[0].numpy().clip(0,1))
plt.axis('off')
plt.subplot(1,3,3)
plt.title("Original")
plt.imshow(train_images[0])
plt.axis('off')
plt.show(block=True)
