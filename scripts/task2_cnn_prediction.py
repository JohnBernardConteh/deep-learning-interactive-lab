#!/usr/bin/env python
# coding: utf-8

# In[2]:


# IMPORT LIBRARIES

from os import environ
environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import os
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array


# In[3]:


# LOAD MODEL AND CLASS NAMES

model_path = "models/flower_cnn_model.keras"
classes_path = "models/flower_class_names.txt"

# Load the trained model
model = load_model(model_path)
print("Loaded model from:", model_path)

# Load class names
with open(classes_path, "r") as f:
    class_names = [line.strip() for line in f.readlines()]
print("Class names:", class_names)

# Image size must match training (same img_height, img_width)
img_height = 180
img_width = 180


# In[4]:


# LOAD AND PREPROCESS A SINGLE IMAGE

# roses flower
img_path = "./datasets/flower_photos/daisy/5547758_eea9edfd54_n.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# In[7]:


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]
pred_index = np.argmax(yhat)
pred_class = class_names[pred_index]
pred_prob = yhat[pred_index]

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))


# In[9]:


# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_daisy_flower1.png", dpi=300)


# In[ ]:





# In[ ]:





# In[10]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  daisy flower
img_path = "./datasets/flower_photos/daisy/43474673_7bb4465a86.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]   # first (and only) sample
pred_index = np.argmax(yhat)                    # index of highest probability
pred_class = class_names[pred_index]            # class label
pred_prob = yhat[pred_index]                    # probability of predicted class

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_daisy_flower2.png", dpi=300)


# In[ ]:





# In[11]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  dandelion
img_path = "./datasets/flower_photos/dandelion/7355522_b66e5d3078_m.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]
pred_index = np.argmax(yhat)
pred_class = class_names[pred_index]
pred_prob = yhat[pred_index]

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_dandelion_flower1.png", dpi=300)


# In[12]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  dandelion
img_path = "./datasets/flower_photos/dandelion/10683189_bd6e371b97.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]
pred_index = np.argmax(yhat)
pred_class = class_names[pred_index]
pred_prob = yhat[pred_index]

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_dandelion_flower2.png", dpi=300)


# In[ ]:





# In[13]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  roses
img_path = "./datasets/flower_photos/roses/12240303_80d87f77a3_n.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]   # first (and only) sample
pred_index = np.argmax(yhat)                    # index of highest probability
pred_class = class_names[pred_index]            # class label
pred_prob = yhat[pred_index]                    # probability of predicted class

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_roses_flower1.png", dpi=300)


# In[14]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  roses
img_path = "./datasets/flower_photos/roses/159079265_d77a9ac920_n.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]   # first (and only) sample
pred_index = np.argmax(yhat)                    # index of highest probability
pred_class = class_names[pred_index]            # class label
pred_prob = yhat[pred_index]                    # probability of predicted class

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_roses_flower2.png", dpi=300)


# In[ ]:





# In[15]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  sunflowers
img_path = "./datasets/flower_photos/sunflowers/6953297_8576bf4ea3.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]   # first (and only) sample
pred_index = np.argmax(yhat)                    # index of highest probability
pred_class = class_names[pred_index]            # class label
pred_prob = yhat[pred_index]                    # probability of predicted class

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_sunflowers_flower1.png", dpi=300)


# In[16]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  sunflowers
img_path = "./datasets/flower_photos/sunflowers/40410686_272bc66faf_m.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]   # first (and only) sample
pred_index = np.argmax(yhat)                    # index of highest probability
pred_class = class_names[pred_index]            # class label
pred_prob = yhat[pred_index]                    # probability of predicted class

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_sunflowers_flower2.png", dpi=300)


# In[ ]:





# In[17]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  tulips
img_path = "./datasets/flower_photos/tulips/10791227_7168491604.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension: shape becomes (1, height, width, channels)
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]
pred_index = np.argmax(yhat)
pred_class = class_names[pred_index]
pred_prob = yhat[pred_index]

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_tulips_flower1.png", dpi=300)


# In[18]:


# LOAD AND PREPROCESS A SINGLE IMAGE

#  tulips
img_path = "./datasets/flower_photos/tulips/65347450_53658c63bd_n.jpg"

# Load the image and resize
img = load_img(img_path, target_size=(img_height, img_width))
# Convert to array
img_array = img_to_array(img)
# Scale to [0, 1]
img_array = img_array / 255.0
# Add batch dimension
img_array = np.expand_dims(img_array, axis=0)


# MAKE PREDICTION

# Predict class probabilities
yhat = model.predict(img_array, verbose=0)[0]
pred_index = np.argmax(yhat)
pred_class = class_names[pred_index]
pred_prob = yhat[pred_index]

print("\nImage path:", img_path)
print("Predicted class:", pred_class)
print("Predicted probability: {:.4f}".format(pred_prob))

# DISPLAY IMAGE WITH PREDICTED LABEL

plt.imshow(img)
plt.axis("off")
plt.title(f"Predicted: {pred_class} ({pred_prob:.2f})")
os.makedirs("images", exist_ok=True)
plt.savefig("images/task2_predicted_tulips_flower2.png", dpi=300)


# In[ ]:





# In[ ]:




