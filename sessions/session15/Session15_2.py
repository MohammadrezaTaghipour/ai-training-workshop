#region

import cv2
import numpy as np
import os
from pathlib import Path
from keras import models

#endregion

_SESSION = Path(__file__).resolve().parent

# final_model = models.load_model(str(_SESSION / 'Final_Model_v2.keras'))
test_captcha = cv2.imread(str(_SESSION / 'testCaptcha.png'))

# print(test_captcha)
# print(test_captcha.shape)

gray_test_captcha = cv2.cvtColor(test_captcha, cv2.COLOR_BGR2GRAY)
# print(gray_test_captcha.shape)
# print(np.max(gray_test_captcha))
# print(np.min(gray_test_captcha))

# RGB => 3 6 1

t, threshold = cv2.threshold(gray_test_captcha, 128, 255, cv2.THRESH_BINARY_INV)

contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

print(len(contours))
# print(contours)









