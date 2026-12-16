#!/usr/bin/env python
# coding: utf-8

# In[3]:


# IMPORT LIBRARIES AND SET SEED

# REMOVE WARNINGS REGARDING CPU/GPU USAGE
from os import environ
environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# useful scikit-learn functions
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

# TensorFlow / Keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import plot_model
from tensorflow.keras.optimizers import Adam, SGD, RMSprop

# for repeatable results:
from tensorflow.random import set_seed
from random import seed

SEED = 3
seed(SEED)
np.random.seed(SEED)
set_seed(SEED)


# In[4]:


# LOAD THE DATA 

# Path to the CSV file 
data_path = "datasets/flower_data.csv"

# Loading the data into a pandas DataFrame
df = pd.read_csv(data_path)


# In[5]:


# First 5 Rows of the Dataset
df.head()


# In[6]:


# Dataset Information
df.info()


# In[7]:


# Extracting Features (X) and Target (y)
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values


# In[8]:


# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)


# In[9]:


# FEATURE SCALING
# StandardScaler
scaler = StandardScaler()

# Fit the scaler on the training data and transform both train and test sets
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# In[20]:


# DEFINE THE MODEL
n_features = X_train.shape[1]  # number of input features

model = Sequential()
model.add(Dense(10, input_shape=(n_features,), activation="relu"))
model.add(Dense(8, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

# Model summary
model.summary()

# Save a visual diagram of the model
plot_model(model, to_file = "images/task1_model_plot1.png", show_shapes = True, show_layer_names = True)


# In[21]:


# COMPILE THE MODEL
model.compile(loss = "binary_crossentropy",
              optimizer = "adam",
              metrics = ["accuracy"])


# In[22]:


# FIT THE MODEL
history = model.fit(X_train, y_train,
                    epochs = 50,
                    batch_size = 16,
                    validation_split = 0.2,
                    verbose = 1)


# In[23]:


# EVALUATE THE MODEL ON TEST DATA
loss, acc = model.evaluate(X_test, y_test, verbose = 0)
print("\nTest Loss: {:.3f}".format(loss))
print("Test Accuracy: {:.3f}".format(acc))

# loss, acc = model.evaluate(X_test, y_test, verbose=0)
# print("Test Loss:", loss)
# print("Test Accuracy:", acc)


# In[24]:


# PLOT TRAINING AND VALIDATION CURVES

def plot_history(hist):
    # Accuracy plot
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(hist.history["accuracy"], label="Train Acc")
    plt.plot(hist.history["val_accuracy"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(hist.history["loss"], label="Train Loss")
    plt.plot(hist.history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    plt.tight_layout()
    # SAVE the image to a PNG file
    plt.savefig("images/task1_training_validation_curves.png")

plot_history(history)


# In[25]:


# MAKE A PREDICTION

# We take the first sample from the test set and predict its class probability.
sample = X_test[0].reshape(1, -1)
yhat = model.predict(sample)[0, 0]
predicted_class = (yhat > 0.5).astype("int32")

print("\nExample prediction on first test sample:")
print("Predicted probability:", yhat)
print("Predicted class:", predicted_class)
print("True class:", y_test[0])


# In[ ]:





# In[30]:


# DEFINE THE MODEL ARCHITECTURE
model_1 = Sequential()
model_1.add(Dense(8, input_shape=(n_features,), activation='relu'))
model_1.add(Dense(1, activation='sigmoid'))

model_1.compile(loss='binary_crossentropy', 
                optimizer='adam', 
                metrics=['accuracy'])

history = model_1.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=0
)

loss, acc = model_1.evaluate(X_test, y_test)
print("Model_1 Test Accuracy:", acc)


# In[33]:


model_2 = Sequential()
model_2.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_2.add(Dense(1, activation='sigmoid'))

model_2.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

history = model_2.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=0
)

loss, acc = model_2.evaluate(X_test, y_test)
print("Model_2 Test Accuracy:", acc)


# In[34]:


model_3 = Sequential()
model_3.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_3.add(Dense(8, activation='relu'))
model_3.add(Dense(1, activation='sigmoid'))
model_3.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

history = model_3.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=0
)

loss, acc = model_3.evaluate(X_test, y_test)
print("Model_3 Test Accuracy:", acc)


# In[36]:


model_4 = Sequential()
model_4.add(Dense(32, input_shape=(n_features,), activation='relu'))
model_4.add(Dense(16, activation='relu'))
model_4.add(Dense(1, activation='sigmoid'))

model_4.compile(loss='binary_crossentropy',
                optimizer='adam',
                metrics=['accuracy'])

history = model_4.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_split=0.2,
    verbose=0
)

loss, acc = model_4.evaluate(X_test, y_test)
print("Model_4 Test Accuracy:", acc)


# In[ ]:





# In[39]:


# epochs=50
# Adam optimiser
model_adam = Sequential()
model_adam.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_adam.add(Dense(8, activation='relu'))
model_adam.add(Dense(1, activation='sigmoid'))

model_adam.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.002), metrics=['accuracy'])

history_adam = model_adam.fit(X_train, y_train, epochs=50, batch_size=16, validation_split=0.2, verbose=0)
val_acc_adam = max(history_adam.history['val_accuracy'])
test_acc_adam = model_adam.evaluate(X_test, y_test, verbose=0)[1]


# SGD optimiser
model_sgd = Sequential()
model_sgd.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_sgd.add(Dense(8, activation='relu'))
model_sgd.add(Dense(1, activation='sigmoid'))

model_sgd.compile(loss='binary_crossentropy', optimizer=SGD(learning_rate=0.002, momentum=0.9), metrics=['accuracy'])

history_sgd = model_sgd.fit(X_train, y_train, epochs=50, batch_size=16, validation_split=0.2, verbose=0)

val_acc_sgd = max(history_sgd.history['val_accuracy'])
test_acc_sgd = model_sgd.evaluate(X_test, y_test, verbose=0)[1]


# Print comparison summary
print("\n Optimiser Comparison (Architecture [16, 8])")
print(f"Adam    -> Best Val Acc: {val_acc_adam:.4f}, Test Acc: {test_acc_adam:.4f}")
print(f"SGD     -> Best Val Acc: {val_acc_sgd:.4f}, Test Acc: {test_acc_sgd:.4f}")


# In[40]:


# VISUALISATION OF TRAINING CURVES

plt.figure(figsize=(10,5))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(history_adam.history['accuracy'], label='Adam - Train Acc')
plt.plot(history_adam.history['val_accuracy'], label='Adam - Val Acc')

plt.plot(history_sgd.history['accuracy'], label='SGD - Train Acc')
plt.plot(history_sgd.history['val_accuracy'], label='SGD - Val Acc')

plt.title("Training & Validation Accuracy for Adam vs SGD")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(history_adam.history['loss'], label='Adam - Train Loss')
plt.plot(history_adam.history['val_loss'], label='Adam - Val Loss')

plt.plot(history_sgd.history['loss'], label='SGD - Train Loss')
plt.plot(history_sgd.history['val_loss'], label='SGD - Val Loss')

plt.title("Training & Validation Loss for Adam vs SGD")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.savefig("images/task1_optimizer_comparison.png", dpi=300)


# In[ ]:





# In[41]:


# epochs=100
# Adam optimiser
model_adam = Sequential()
model_adam.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_adam.add(Dense(8, activation='relu'))
model_adam.add(Dense(1, activation='sigmoid'))
model_adam.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.002), metrics=['accuracy'])

history_adam = model_adam.fit(X_train, y_train, epochs=100, batch_size=16, validation_split=0.2, verbose=0)
val_acc_adam = max(history_adam.history['val_accuracy'])
test_acc_adam = model_adam.evaluate(X_test, y_test, verbose=0)[1]


# SGD optimiser
model_sgd = Sequential()
model_sgd.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_sgd.add(Dense(8, activation='relu'))
model_sgd.add(Dense(1, activation='sigmoid'))
model_sgd.compile(loss='binary_crossentropy', optimizer=SGD(learning_rate=0.002, momentum=0.9), metrics=['accuracy'])

history_sgd = model_sgd.fit(X_train, y_train, epochs=100, batch_size=16, validation_split=0.2, verbose=0)

val_acc_sgd = max(history_sgd.history['val_accuracy'])
test_acc_sgd = model_sgd.evaluate(X_test, y_test, verbose=0)[1]


# Print comparison summary
print("\n Optimiser Comparison (Architecture [16, 8]) ")
print(f"Adam    -> Best Val Acc: {val_acc_adam:.4f}, Test Acc: {test_acc_adam:.4f}")
print(f"SGD     -> Best Val Acc: {val_acc_sgd:.4f}, Test Acc: {test_acc_sgd:.4f}")


# In[47]:


# VISUALISATION OF TRAINING CURVES (100 Epochs)

plt.figure(figsize=(12,5))

# Plot Accuracy
plt.subplot(1, 2, 1)
plt.plot(history_adam.history['accuracy'], label='Adam - Train Accuracy')
plt.plot(history_adam.history['val_accuracy'], label='Adam - Val Accuracy')

plt.plot(history_sgd.history['accuracy'], label='SGD - Train Accuracy')
plt.plot(history_sgd.history['val_accuracy'], label='SGD - Val Accuracy')

plt.title("Training & Validation Accuracy (100 Epochs)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Plot Loss
plt.subplot(1, 2, 2)
plt.plot(history_adam.history['loss'], label='Adam - Train Loss')
plt.plot(history_adam.history['val_loss'], label='Adam - Val Loss')

plt.plot(history_sgd.history['loss'], label='SGD - Train Loss')
plt.plot(history_sgd.history['val_loss'], label='SGD - Val Loss')

plt.title("Training & Validation Loss (100 Epochs)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
# Save loss plot
plt.savefig("images/task1_optimizer_comparison_100_epochs.png", dpi=300)


# In[ ]:





# In[48]:


# epochs=50
# batch_size=32
# Adam optimiser
model_adam = Sequential()
model_adam.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_adam.add(Dense(8, activation='relu'))
model_adam.add(Dense(1, activation='sigmoid'))
model_adam.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.002), metrics=['accuracy'])

history_adam = model_adam.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, verbose=0)
val_acc_adam = max(history_adam.history['val_accuracy'])
test_acc_adam = model_adam.evaluate(X_test, y_test, verbose=0)[1]


# SGD optimiser
model_sgd = Sequential()
model_sgd.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_sgd.add(Dense(8, activation='relu'))
model_sgd.add(Dense(1, activation='sigmoid'))
model_sgd.compile(loss='binary_crossentropy', optimizer=SGD(learning_rate=0.002, momentum=0.9), metrics=['accuracy'])

history_sgd = model_sgd.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, verbose=0)

val_acc_sgd = max(history_sgd.history['val_accuracy'])
test_acc_sgd = model_sgd.evaluate(X_test, y_test, verbose=0)[1]


# Print comparison summary
print("\n Optimiser Comparison (Architecture [16, 8]) ")
print(f"Adam    -> Best Val Acc: {val_acc_adam:.4f}, Test Acc: {test_acc_adam:.4f}")
print(f"SGD     -> Best Val Acc: {val_acc_sgd:.4f}, Test Acc: {test_acc_sgd:.4f}")


# In[49]:


# VISUALISATION OF TRAINING CURVES (Batch=32)

plt.figure(figsize=(12,5))

# Accuracy Plots
plt.subplot(1, 2, 1)
plt.plot(history_adam.history['accuracy'], label='Adam - Train Accuracy')
plt.plot(history_adam.history['val_accuracy'], label='Adam - Val Accuracy')

plt.plot(history_sgd.history['accuracy'], label='SGD - Train Accuracy')
plt.plot(history_sgd.history['val_accuracy'], label='SGD - Val Accuracy')

plt.title("Training & Validation Accuracy (Batch Size = 32)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Loss Plots
plt.subplot(1, 2, 2)
plt.plot(history_adam.history['loss'], label='Adam - Train Loss')
plt.plot(history_adam.history['val_loss'], label='Adam - Val Loss')

plt.plot(history_sgd.history['loss'], label='SGD - Train Loss')
plt.plot(history_sgd.history['val_loss'], label='SGD - Val Loss')

plt.title("Training & Validation Loss (Batch Size = 32)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
# Save loss plot
plt.savefig("images/task1_optimizer_comparison_batch32.png", dpi=300)


# In[ ]:





# In[ ]:





# In[56]:


# epochs=100
# batch_size=32
# Adam optimiser
model_adam = Sequential()
model_adam.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_adam.add(Dense(8, activation='relu'))
model_adam.add(Dense(1, activation='sigmoid'))
model_adam.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.002), metrics=['accuracy'])

history_adam = model_adam.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)
val_acc_adam = max(history_adam.history['val_accuracy'])
test_acc_adam = model_adam.evaluate(X_test, y_test, verbose=0)[1]


# SGD optimiser
model_sgd = Sequential()
model_sgd.add(Dense(16, input_shape=(n_features,), activation='relu'))
model_sgd.add(Dense(8, activation='relu'))
model_sgd.add(Dense(1, activation='sigmoid'))
model_sgd.compile(loss='binary_crossentropy', optimizer=SGD(learning_rate=0.002, momentum=0.9), metrics=['accuracy'])

history_sgd = model_sgd.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=0)

val_acc_sgd = max(history_sgd.history['val_accuracy'])
test_acc_sgd = model_sgd.evaluate(X_test, y_test, verbose=0)[1]

# Print comparison summary
print("\n Optimiser Comparison (Architecture [16, 8])")
print(f"Adam    -> Best Val Acc: {val_acc_adam:.4f}, Test Acc: {test_acc_adam:.4f}")
print(f"SGD     -> Best Val Acc: {val_acc_sgd:.4f}, Test Acc: {test_acc_sgd:.4f}")


# In[57]:


# VISUALISATION OF TRAINING CURVES

plt.figure(figsize=(12,5))

# Accuracy Plot
plt.subplot(1, 2, 1)
plt.plot(history_adam.history['accuracy'], label='Adam - Train Accuracy')
plt.plot(history_adam.history['val_accuracy'], label='Adam - Validation Accuracy')

plt.plot(history_sgd.history['accuracy'], label='SGD - Train Accuracy')
plt.plot(history_sgd.history['val_accuracy'], label='SGD - Validation Accuracy')

plt.title("Training & Validation Accuracy (Epochs = 100, Batch Size = 32)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

# Loss Plot
plt.subplot(1, 2, 2)
plt.plot(history_adam.history['loss'], label='Adam - Train Loss')
plt.plot(history_adam.history['val_loss'], label='Adam - Validation Loss')

plt.plot(history_sgd.history['loss'], label='SGD - Train Loss')
plt.plot(history_sgd.history['val_loss'], label='SGD - Validation Loss')

plt.title("Training & Validation Loss (Epochs = 100, Batch Size = 32)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
# Save loss plot
plt.savefig("images/task1_training_curves_epochs100_batch32.png", dpi=300)


# In[ ]:





# In[58]:


# FINAL MODEL: RECOMMENDED FOR TASK 1

# Build the final model
final_model = Sequential()
final_model.add(Dense(16, activation="relu", input_shape=(X_train.shape[1],)))
final_model.add(Dense(8, activation="relu"))
final_model.add(Dense(1, activation="sigmoid"))

# Compile the model
final_model.compile(
    optimizer=Adam(learning_rate=0.002),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Show model summary
final_model.summary()

# Train the final model
final_history = final_model.fit(X_train, y_train, epochs=100, batch_size=16, validation_data=(X_test, y_test), verbose=1)

# Evaluate final model
final_loss, final_accuracy = final_model.evaluate(X_test, y_test, verbose=0)

print("\nFINAL MODEL PERFORMANCE")
print(f"Test Loss: {final_loss:.4f}")
print(f"Test Accuracy: {final_accuracy * 100:.2f}%")


# In[ ]:





# In[59]:


# TRAINING AND VALIDATION CURVES (FINAL MODEL)

plt.figure(figsize=(10, 4))

# Accuracy Plot
plt.subplot(1, 2, 1)
plt.plot(final_history.history["accuracy"], label="Train Accuracy")
plt.plot(final_history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)

# Loss Plot
plt.subplot(1, 2, 2)
plt.plot(final_history.history["loss"], label="Train Loss")
plt.plot(final_history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid(True)

# Adjust layout and save figure
plt.tight_layout()
plt.savefig("images/task1_final_model_training_curves.png", dpi=300)


# In[ ]:




