#!/usr/bin/env python
# coding: utf-8

# In[35]:


# IMPORT LIBRARIES AND SET SEED

from os import environ
environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.optimizers import Adam


from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN, LSTM, GRU

from tensorflow.keras.layers import Dropout
from tensorflow.keras.regularizers import l2

from tensorflow.random import set_seed
from random import seed

# for repeatable results
SEED = 3
seed(SEED)
np.random.seed(SEED)
set_seed(SEED)


# In[15]:


# HELPER FUNCTION: MAKE SEQUENCES

def splitSequence(seq, n_steps):

    # ensure seq is 2D (N,1)
    seq = np.array(seq).reshape(-1, 1)

    # empty Python lists to store sequences
    X, y = [], []

    for i in range(len(seq)):
        # index of the last element of the current window
        lastIndex = i + n_steps

        # if window goes past the end of the sequence, stop
        if lastIndex > len(seq) - 1:
            break

        # input sequence (from i to lastIndex-1)
        seq_X = seq[i:lastIndex]
        # output value (the element after the input window)
        seq_y = seq[lastIndex]

        # append to lists
        X.append(seq_X)
        y.append(seq_y)

    # convert to numpy arrays
    X = np.array(X)
    y = np.array(y)

    # reshape X to (samples, timesteps, features)
    # here features = 1 (only one sunspot value per time step)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    return X, y


# In[16]:


# LOAD AND INSPECT THE DATA

# Path to sunspots CSV file
data_path = "datasets/sunspots_data.csv"

# Load CSV into a pandas DataFrame
df = pd.read_csv(data_path)

df.head()


# In[17]:


sunspots = df.iloc[:, 1].values.reshape(-1, 1)
n_samples = len(sunspots)
print("\nNumber of time steps:", n_samples)

# plot the raw series
plt.figure(figsize=(10, 4))
plt.plot(sunspots)
plt.xlabel("Time step (months)")
plt.ylabel("Monthly Mean Total Sunspot Number")
plt.title("Original Sunspot Time Series")
plt.tight_layout()
plt.savefig("images/task3_sunspots_original_series.png", dpi=300)


# In[18]:


# TRAIN / VALIDATION SPLIT

t_end = int(0.8 * n_samples)

# Training portion (from start up to t_end)
data = sunspots[:t_end]
# Validation portion (from t_end to end)
test = sunspots[t_end:]

print("\nTraining samples:", data.shape[0])
print("Validation samples:", test.shape[0])


# In[19]:


# SCALING (MIN-MAX)

scaler = MinMaxScaler()
scaler.fit(data)            # fit only on training data
data_scaled = scaler.transform(data)
test_scaled = scaler.transform(test)


# In[20]:


# CREATE SEQUENCES FOR RNN

n_steps = 12

X_train, y_train = splitSequence(data_scaled, n_steps)
X_val, y_val     = splitSequence(test_scaled, n_steps)

print("\nShape of X_train:", X_train.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of X_val:", X_val.shape)
print("Shape of y_val:", y_val.shape)


# In[22]:


# RESHAPE FOR RNN (samples, timesteps, features)
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_val   = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))

print("Reshaped X_train:", X_train.shape)
print("Reshaped X_val:", X_val.shape)


# In[23]:


model = Sequential()
model.add(SimpleRNN(32, activation='tanh', return_sequences=False, input_shape=(n_steps, 1)))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')


# In[24]:


# BASELINE RNN: SimpleRNN MODEL FOR SUNSPOT PREDICTION

# Create a simple RNN with 50 units and tanh activation (as taught in class)
baseline_model = Sequential()

baseline_model.add(SimpleRNN(50, activation='tanh',))
baseline_model.add(Dense(1))

# Compile using MSE + Adam (default recommended optimiser)
baseline_model.compile(loss='mean_squared_error', optimizer='adam')

# Show model summary
baseline_model.summary()


# In[25]:


# Train the model (keep epochs small for baseline comparison)
baseline_history = baseline_model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=0
)

# Predict on validation set (still scaled)
baseline_val_pred = baseline_model.predict(X_val, verbose=0)

# Compute RMSE in scaled space
baseline_rmse = np.sqrt(mean_squared_error(y_val, baseline_val_pred))

print(f"Validation RMSE (scaled): {baseline_rmse:.4f}")


# In[32]:


# PLOT TRAINING CURVES FOR SIMPLE RNN

import os
os.makedirs("images", exist_ok=True)

plt.figure(figsize=(8,4))
plt.plot(baseline_history.history['loss'], label='Train Loss')
plt.plot(baseline_history.history['val_loss'], label='Val Loss')
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("SimpleRNN Training & Validation Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("images/task3_simplernn_training_validation_curves.png", dpi=300)


# In[33]:


# HYBRID MODEL: GRU + SimpleRNN
model = Sequential()
model.add(GRU(100, activation='tanh', return_sequences=True, input_shape=(n_steps, 1)))
model.add(SimpleRNN(100, activation='tanh'))
model.add(Dense(50))
model.add(Dense(1))

# Compile model
model.compile(loss='mean_squared_error', optimizer='adam')

# Train the model
history_hybrid = model.fit(
    X_train, y_train,
    epochs=100,
    verbose=0,
    validation_data=(X_val, y_val)
)

# Evaluate
val_loss = model.evaluate(X_val, y_val, verbose=2)
print("Validation Loss:", val_loss)


# In[34]:


# Predict
y_val_pred = model.predict(X_val)

# Invert scaling
y_val_true = scaler.inverse_transform(y_val.reshape(-1,1))
y_val_pred = scaler.inverse_transform(y_val_pred)

# Plot
plt.figure(figsize=(10,4))
plt.plot(y_val_true, label="Actual")
plt.plot(y_val_pred, label="Predicted")
plt.title("Hybrid GRU + SimpleRNN Prediction on Sunspots")
plt.xlabel("Time Step")
plt.ylabel("Sunspots")
plt.legend()
plt.tight_layout()
plt.savefig("images/task3_sunspots_hybrid_plot.png", dpi=300)


# In[ ]:





# In[ ]:





# In[36]:


# Add Dropout + Regularisation (Hybrid Model)
model = Sequential()

# GRU layer with L2 regularisation
model.add(GRU(100, activation='tanh', return_sequences=True, kernel_regularizer=l2(0.001), input_shape=(n_steps, 1)))
model.add(Dropout(0.3))

# SimpleRNN layer with L2 regularisation
model.add(SimpleRNN(100, activation='tanh', kernel_regularizer=l2(0.001)))
model.add(Dropout(0.3))

# Dense layers
model.add(Dense(50, activation="relu"))
model.add(Dense(1))

model.compile(loss='mean_squared_error', optimizer='adam')

history_reg = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=0
)


# In[37]:


# Build LSTM + GRU Model

model_lstm_gru = Sequential()

model_lstm_gru.add(LSTM(100, activation='tanh', return_sequences=True, input_shape=(n_steps, 1)))

model_lstm_gru.add(GRU(100, activation='tanh'))

model_lstm_gru.add(Dense(50, activation='relu'))
model_lstm_gru.add(Dense(1))

model_lstm_gru.compile(loss='mean_squared_error', optimizer='adam')

history_lstm_gru = model_lstm_gru.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=0
)

loss_lstm_gru = model_lstm_gru.evaluate(X_val, y_val, verbose=2)
print("LSTM + GRU Validation Loss:", loss_lstm_gru)


# In[ ]:





# In[38]:


# Build LSTM + SimpleRNN Model

model_lstm_rnn = Sequential()
model_lstm_rnn.add(LSTM(100, activation='tanh', return_sequences=True, input_shape=(n_steps, 1)))
model_lstm_rnn.add(SimpleRNN(100, activation='tanh'))
model_lstm_rnn.add(Dense(50, activation='relu'))
model_lstm_rnn.add(Dense(1))

model_lstm_rnn.compile(loss='mean_squared_error', optimizer='adam')

history_lstm_rnn = model_lstm_rnn.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=0
)

loss_lstm_rnn = model_lstm_rnn.evaluate(X_val, y_val, verbose=2)
print("LSTM + RNN Validation Loss:", loss_lstm_rnn)


# In[ ]:





# In[41]:


# FINAL MODEL: GRU + SimpleRNN

final_model = Sequential()
final_model.add(GRU(100, activation='tanh', return_sequences=True, input_shape=(n_steps, 1)))
final_model.add(SimpleRNN(100, activation='tanh'))

final_model.add(Dense(50))
final_model.add(Dense(1))

# Compile model
final_model.compile(loss='mean_squared_error',optimizer='adam')

# Model summary
final_model.summary()

# Train final model
history_final = final_model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_val, y_val),
    verbose=0
)

# Evaluate final model
final_val_loss = final_model.evaluate(X_val, y_val, verbose=2)
print("Final Model Validation Loss:", final_val_loss)


# In[ ]:





# In[43]:


# VISUALISATION 1: TRAINING vs VALIDATION LOSS

plt.figure(figsize=(10,4))
plt.plot(history_final.history['loss'], label='Training Loss')
plt.plot(history_final.history['val_loss'], label='Validation Loss')

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error (MSE)")
plt.title("Final GRU + SimpleRNN Model: Training vs Validation Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("images/task3_final_training_validation_loss.png", dpi=300)


# In[ ]:





# In[44]:


# Predict
y_val_pred = final_model.predict(X_val)

# Inverse scaling (important for interpretation)

y_val_true = scaler.inverse_transform(y_val.reshape(-1, 1))
y_val_pred = scaler.inverse_transform(y_val_pred)


# In[ ]:





# In[47]:


# Plot predictions vs actual (Final GRU + SimpleRNN Model)
plt.figure(figsize=(10, 4))
plt.plot(y_val_true, label="Actual")
plt.plot(y_val_pred, label="Predicted")

plt.title("Final GRU + SimpleRNN Model Predictions")
plt.xlabel("Time Step")
plt.ylabel("Sunspot Number")
plt.legend()

plt.tight_layout()
plt.savefig("images/task3_final_gru_rnn_predictions.png", dpi=300)


# In[ ]:





# In[ ]:




