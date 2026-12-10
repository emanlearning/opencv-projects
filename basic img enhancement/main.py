import cv2
import numpy as np
import matplotlib.pyplot as plt


# Changing brightness
img = cv2.imread("New_Zealand_Coast.jpg")

cv2.imshow("Original", img)
cv2.waitKey(0)
cv2.destroyWindow("Original")

matrix_high_contrast= np.ones(img.shape) * 1.2
matrix_low_contrast = np.ones(img.shape) * 0.8

img_darker = np.uint8(cv2.multiply(np.float64(img), matrix_low_contrast))
img_brighter = np.uint8(np.clip(cv2.multiply(np.float64(img), matrix_high_contrast), 0, 255))

cv2.imshow("Darker", img_darker)
cv2.waitKey(0)
cv2.destroyWindow("Darker")

cv2.imshow("Brighter", img_brighter)
cv2.waitKey(0)
cv2.destroyWindow("Brighter")

plt.figure(figsize=[15, 5])
plt.subplot(141); plt.imshow(img) ; plt.title("Original")
plt.subplot(142); plt.imshow(img_darker) ; plt.title("Brighter")
plt.subplot(143); plt.imshow(img_brighter) ; plt.title("Darker")


# Making info dominant
img_building = cv2.imread("building-windows.jpg", 0)

retval, img_thresh = cv2.threshold(img_building, 100, 255, cv2.THRESH_BINARY)
cv2.imshow("Thresh", img_thresh)
cv2.waitKey(0)
cv2.destroyWindow("Thresh")

img_music = cv2.imread("Piano_Sheet_Music.png", 0)

cv2.imshow("Original", img_music)
cv2.waitKey(0)
cv2.destroyWindow("Original")

retval, img_thresh_1 = cv2.threshold(img_music, 50, 255, cv2.THRESH_BINARY)
cv2.imshow("Thresh_1", img_thresh_1)
cv2.waitKey(0)
cv2.destroyWindow("Thresh_1")

retval, img_thresh_2 = cv2.threshold(img_music, 130, 255, cv2.THRESH_BINARY)
cv2.imshow("Thresh_2", img_thresh_2)
cv2.waitKey(0)
cv2.destroyWindow("Thresh_2")

img_adp = cv2.adaptiveThreshold(img_music, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 11, 7)
cv2.imshow("Thresh_adp", img_adp)
cv2.waitKey(0)
cv2.destroyWindow("Thresh_adp")


# Changing background
img_coca = cv2.imread("coca-cola-logo.png")
logo_h = img_coca.shape[0]
logo_w = img_coca.shape[1]
cv2.imshow("Original", img_coca)
cv2.waitKey(0)
cv2.destroyWindow("Original")

img_color = cv2.imread("checkerboard_color.png", 1)
img_color = cv2.resize(img_color, (logo_h, logo_w), interpolation=cv2.INTER_AREA)
cv2.imshow("Original", img_color)
cv2.waitKey(0)
cv2.destroyWindow("Original")

img_coca_gray = cv2.cvtColor(img_coca, cv2.COLOR_BGR2GRAY)
retval, img_mask = cv2.threshold(img_coca_gray, 127, 255, cv2.THRESH_BINARY)
cv2.imshow("gray", img_mask)
cv2.waitKey(0)
cv2.destroyWindow("gray")

img_coca_gray_inv = cv2.bitwise_not(img_mask)
cv2.imshow("inv", img_coca_gray_inv)
cv2.waitKey(0)
cv2.destroyWindow("inv")

img_background = cv2.bitwise_and(img_color, img_color, mask=img_mask)
cv2.imshow("background", img_background)
cv2.waitKey(0)
cv2.destroyWindow("background")

img_foreground = cv2.bitwise_and(img_coca, img_coca, mask=img_coca_gray_inv)
cv2.imshow("foreground", img_foreground)
cv2.waitKey(0)
cv2.destroyWindow("foreground")

img = cv2.add(img_foreground, img_background)
cv2.imshow("img", img)
cv2.waitKey(0)
cv2.destroyWindow("img")

cv2.imwrite("yooo_here_madeeeeeeeee.png", img)


