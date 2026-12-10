import cv2

img1 = cv2.imread("coca-cola-logo.png")

# flip img
window1 = cv2.namedWindow("W1")

img1_flip = cv2.flip(img1, 0)

cv2.imshow("W1", img1)
cv2.imshow("W1", img1_flip)
cv2.waitKey(0)
cv2.destroyWindow("W1")

# crop image
window2 = cv2.namedWindow("W2")
dim = (400, 500)
img2 = cv2.resize(img1, dim, interpolation = cv2.INTER_AREA)

cv2.imshow("W2", img2)

print(img1)
cv2.waitKey(0)
cv2.destroyWindow("W2")