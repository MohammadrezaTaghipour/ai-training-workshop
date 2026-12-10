#!/usr/bin/env python
# coding: utf-8

# In[3]:


import numpy as np
from tensorflow import keras
from keras.constraints import MaxNorm
from sklearn.preprocessing import OneHotEncoder


# In[6]:


from keras.models import Sequential
from keras.layers import Conv2D,MaxPool2D,Dense,Dropout,Flatten
from keras.layers import BatchNormalization
from keras.utils import to_categorical
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from keras.datasets import mnist
from keras.datasets import fashion_mnist
from keras.datasets import cifar10


# In[7]:


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


# In[8]:


(X_train, y_train), (X_test, y_test) = cifar10.load_data()


# In[13]:


y_train.shape
y_test.shape


# In[17]:


y_train[11]


# In[15]:


plt.imshow(X_train[11])
#


# In[18]:


X_train = X_train.astype('float32')
X_test = X_test.astype('float32')
X_train = X_train / 255.0
X_test = X_test / 255.0


# In[19]:


X_train


# In[20]:


y_train = to_categorical(y_train)
y_test = to_categorical(y_test)


# In[22]:


y_train[11]


# In[23]:


y_test.shape


# In[24]:


X_train.shape[1:]


# In[25]:


model = Sequential()


# In[26]:


model.add(Conv2D(32,(3,3),padding="same",activation='relu',input_shape=X_train.shape[1:]))


# In[27]:


model.add(Conv2D(64,(3,3),padding="same",activation='relu'))


# In[28]:


model.add(MaxPool2D(2))


# In[29]:


model.add(Conv2D(128,(3,3),padding="same",activation='relu'))


# In[30]:


model.add(MaxPool2D(2))


# In[31]:


model.add(Conv2D(128,(3,3),padding="same",activation='relu'))


# In[32]:


model.add(Flatten())

