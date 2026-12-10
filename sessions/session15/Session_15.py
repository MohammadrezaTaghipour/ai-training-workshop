import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"


# CRISP

# Business Understanding
# Data Understanding
# Data Preparation
# Modeling

# scikit-learn


# Python => 3.12
# Tensorflow => 2.21.0
# Numpy => 2.5.5

# X => unstructured data => Images
# y => Folder Names

# pip install opencv-python
# built-in package


# region Import Libraries

import cv2 as cv
import glob
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from keras import layers, models

_SESSION = Path(__file__).resolve().parent
# Digit folders already live with Session 13; do not copy them again.
_KAPTCHA = _SESSION.parent / "session13" / "kaptcha" / "*" / "*"


# pip install keras
# pip install tensorflow
# Python

# endregion



# Training Set => Model:
# Final Model => Images, Labels

# region Data Preparation
def load_data(dataset: str):
    images = []
    labels = []

    for item in glob.glob(dataset):
        img = cv.imread(item)
        # Data Preparation
        # resize
        img = cv.resize(img, (32, 32))  # Conformed متحدالشکل
        # normalize
        # img = img / 255.0
        img = cv.normalize(
            img,
            None,
            alpha=0,
            beta=1,
            norm_type=cv.NORM_MINMAX,
            dtype=cv.CV_32FC3)
        images.append(img)
        label = item.split("\\")[-2]
        labels.append(label)

    lb = LabelBinarizer()
    labels = lb.fit_transform(labels)
    images = np.array(images)

    # x_train, x_test, y_train, y_test = train_test_split(
    #     images,
    #     labels,
    #     random_state=42,
    #     test_size=0.2)

    # return x_train, x_test, y_train, y_test

    return images, labels

# Template
def cnnModel():
    cnn_model = models.Sequential(
        [
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Flatten(),
            layers.Dense(32, activation='relu'),
            layers.Dense(9, activation='softmax') # Label
        ]
    )
    cnn_model.compile(loss='categorical_crossentropy',
                      optimizer='adam',
                      metrics=['accuracy']
                      )
    return cnn_model

# matplotlib
def show_result(finale_model):
    plt.style.use("ggplot")
    plt.plot(finale_model.history['accuracy'], label="train_accuracy")
    plt.plot(finale_model.history['val_accuracy'], label="validation accuracy")
    plt.plot(finale_model.history['loss'], label="train loss")
    plt.plot(finale_model.history['val_loss'], label="validation loss")
    plt.legend(loc='upper right')
    plt.xlabel("epochs")
    plt.ylabel("loss/accuracy")
    plt.title("Digit Classification Model")
    plt.show()

# x_train, x_test, y_train, y_test = load_data("kaptcha\\*\\*")
x, y = load_data(str(_KAPTCHA))

cnn_model = cnnModel()
final_model = cnn_model.fit(
                            # x = x_train,
                            # y = y_train,
                            x = x,
                            y = y,
                            batch_size = 32,
                            epochs = 20
                            # , validation_data= (x_test, y_test)
                            )

from rich import print

# print(final_model.history)
# show_result(final_model)
# cnn_model.save("Final_Model_v1.keras")
cnn_model.save(str(_SESSION / "Final_Model_v2.keras"))

