#!/usr/bin/env python
# coding: utf-8

# In[1]:


# IMPORT LIBRARIES AND SET SEED
from os import environ
environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # hide TF warnings

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense, Dropout
from tensorflow.keras.utils import image_dataset_from_directory, img_to_array
from tensorflow.random import set_seed
from random import seed

# for repeatable results:
SEED = 3
seed(SEED)
np.random.seed(SEED)
set_seed(SEED)


# In[2]:


# SET DATA PATH AND BASIC PARAMETERS

# Path to the folder where I extracted flower_photos.tgz
data_dir = "./datasets/flower_photos/"

# Starting with a small batch for memory safety
num_images = 500

# All images will be resized to the same dimensions
img_height = 180
img_width = 180


# In[3]:


# LOAD A BATCH OF IMAGES FROM DIRECTORY

data = image_dataset_from_directory(
    data_dir,
    batch_size=num_images,
    image_size=(img_height, img_width),
    shuffle=True  # shuffle images before batching
)

# Get the class names (folder names)
class_names = data.class_names
print("Class names:", class_names)


# In[5]:


# EXTRACT IMAGES AND LABELS INTO NUMPY ARRAYS

# We only want a single batch of up to 500 images
for images, labels in data:
    print("Images batch shape:", images.shape)
    print("Labels batch shape:", labels.shape)
    # Convert labels to numpy array
    labels = np.asarray(labels)
    # Convert images to numpy array and scale to [0, 1]
    img = np.zeros(images.shape)
    for i in range(images.shape[0]):
        img[i] = img_to_array(images[i])
    img = img / 255.0
    break  # keep only the first batch


# In[7]:


# TRAIN/VALIDATION SPLIT

# Split into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    img, labels,
    test_size=0.2,
    random_state=SEED,
    stratify=labels
)

print("Training images shape:", X_train.shape)
print("Validation images shape:", X_val.shape)

# Determine input shape and number of classes
in_shape = X_train.shape[1:] # (height, width, channels)
n_classes = len(np.unique(y_train)) # number of flower categories
print("Input shape:", in_shape)
print("Number of classes:", n_classes)


# In[25]:


# DEFINE THE CNN MODEL

model = Sequential()
model.add(Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=in_shape))
model.add(MaxPooling2D((2, 2)))
model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D((2, 2)))
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(n_classes, activation='softmax'))

# Show model summary
model.summary()


# In[26]:


# COMPILE THE MODEL
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# In[27]:


# FIT THE MODEL
epochs = 15
batch_size = 32

history = model.fit(
    X_train, y_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_data=(X_val, y_val),
    verbose=0
)


# In[28]:


# EVALUATE THE MODEL
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
print("\nValidation Loss: {:.3f}".format(val_loss))
print("Validation Accuracy: {:.3f}".format(val_acc))


# In[29]:


# PLOT AND SAVE TRAINING CURVES

os.makedirs("images", exist_ok=True)

def plot_history(hist):
    # Accuracy
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist.history['accuracy'], label='Train Acc')
    plt.plot(hist.history['val_accuracy'], label='Val Acc')
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training & Validation Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(hist.history['loss'], label='Train Loss')
    plt.plot(hist.history['val_loss'], label='Val Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("images/task2_training_curves.png", dpi=300)
  

plot_history(history)


# In[32]:


# SAVE MODEL AND CLASS NAMES
'''
os.makedirs("models", exist_ok=True)

# Save the trained model as required (.keras file)
model_path = "models/flower_cnn_model.keras"
model.save(model_path)
print("\nModel saved to:", model_path)

# Save class names to a text file (for use in prediction script)
classes_path = "models/flower_class_names.txt"
with open(classes_path, "w") as f:
    for name in class_names:
        f.write(name + "\n")
print("Class names saved to:", classes_path)

'''


# In[ ]:





# In[ ]:





# In[34]:


# ARCHITECTURE COMPARISON

def build_cnn_arch(filters1, filters2, dense_units):
    model = Sequential()
    model.add(Conv2D(filters1, (3,3), activation='relu', padding='same', input_shape=in_shape))
    model.add(MaxPooling2D((2,2)))

    model.add(Conv2D(filters2, (3,3), activation='relu', padding='same'))
    model.add(MaxPooling2D((2,2)))

    model.add(Flatten())
    model.add(Dense(dense_units, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(n_classes, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


architectures = [
    ("Small CNN", 16, 32, 64),
    ("Medium CNN", 32, 64, 128),
    ("Large CNN", 64, 128, 256),
]

arch_results = {}

for name, f1, f2, du in architectures:
    print("\nRunning Architecture:", name)
    arch_model = build_cnn_arch(f1, f2, du)
    arch_history = arch_model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=0
    )
    best_acc = max(arch_history.history['val_accuracy'])
    print(f"{name} - Best Validation Accuracy: {best_acc:.4f}")
    arch_results[name] = best_acc


# In[ ]:





# In[ ]:





# In[36]:


# ACTIVATION FUNCTION TEST

def build_activation_test(activation):
    model = Sequential()
    model.add(Conv2D(32, (3,3), activation=activation, padding='same', input_shape=in_shape))
    model.add(MaxPooling2D((2,2)))

    model.add(Conv2D(64, (3,3), activation=activation, padding='same'))
    model.add(MaxPooling2D((2,2)))

    model.add(Flatten())
    model.add(Dense(128, activation=activation))
    model.add(Dropout(0.5))
    model.add(Dense(n_classes, activation='softmax'))

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

activations = ["relu", "sigmoid"]
activation_results = {}

for act in activations:
    print(f"\nTesting Activation Function: {act.upper()}")
    act_model = build_activation_test(act)
    act_history = act_model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=0
    )
    best_acc = max(act_history.history['val_accuracy'])
    print(f"Activation {act} - Best Validation Accuracy: {best_acc:.4f}")
    activation_results[act] = best_acc


# In[ ]:





# In[ ]:





# In[37]:


# OPTIMISER COMPARISON (Adam vs SGD)

def build_optimizer_test(optimizer):
    model = Sequential()
    model.add(Conv2D(32, (3,3), activation='relu',
                     padding='same', input_shape=in_shape))
    model.add(MaxPooling2D((2,2)))

    model.add(Conv2D(64, (3,3), activation='relu', padding='same'))
    model.add(MaxPooling2D((2,2)))

    model.add(Flatten())
    model.add(Dense(128, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(n_classes, activation='softmax'))

    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

optimisers = ["adam", "sgd"]
optimiser_results = {}

for opt in optimisers:
    print(f"\nTesting Optimiser: {opt.upper()}")
    opt_model = build_optimizer_test(opt)
    opt_history = opt_model.fit(
        X_train, y_train,
        epochs=5,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=0
    )
    best_acc = max(opt_history.history['val_accuracy'])
    print(f"Optimiser {opt} - Best Validation Accuracy: {best_acc:.4f}")
    optimiser_results[opt] = best_acc


# In[ ]:





# In[ ]:





# In[39]:


# FINAL MODEL FOR TASK 2 (based on best experiment results above)

final_model = Sequential()

# First convolutional block
final_model.add(Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=in_shape))
final_model.add(MaxPooling2D((2, 2)))

# Second convolutional block
final_model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
final_model.add(MaxPooling2D((2, 2)))

# Flatten feature maps
final_model.add(Flatten())

# Dense layer
final_model.add(Dense(128, activation='relu'))

# Dropout to reduce overfitting
final_model.add(Dropout(0.5))

# Output layer (softmax for multi-class classification)
final_model.add(Dense(n_classes, activation='softmax'))

# Compile final model using ADAM (best optimiser)
final_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train the final model
final_history = final_model.fit(
    X_train,
    y_train,
    epochs=15,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=1
)

# Evaluate final performance
final_val_loss, final_val_acc = final_model.evaluate(X_val, y_val, verbose=0)
print("\nFINAL MODEL PERFORMANCE")
print("Validation Loss:", round(final_val_loss, 3))
print("Validation Accuracy:", round(final_val_acc, 3))

# Save final model
final_model.save("models/flower_cnn_model.keras")


# In[ ]:





# In[40]:


# VISUALISE FINAL MODEL TRAINING CURVES

os.makedirs("images", exist_ok=True)

plt.figure(figsize=(12,5))

# Accuracy plot
plt.subplot(1,2,1)
plt.plot(final_history.history['accuracy'], label='Train Acc')
plt.plot(final_history.history['val_accuracy'], label='Val Acc')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Final Model: Training vs Validation Accuracy")
plt.legend()

# Loss plot
plt.subplot(1,2,2)
plt.plot(final_history.history['loss'], label='Train Loss')
plt.plot(final_history.history['val_loss'], label='Val Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Final Model: Training vs Validation Loss")
plt.legend()

plt.tight_layout()
plt.savefig("images/task2_final_model_training_curves.png", dpi=300)


# In[ ]:





# In[ ]:




