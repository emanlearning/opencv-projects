import cv2
import numpy as np

# Read images
img1 = cv2.imread("form.jpg")
img2 = cv2.imread("scanned-form.jpg")

# Convert to grayscale for feature detection
img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# Detect ORB features and compute descriptors
MAX_NUM_FEATURES = 500
orb = cv2.ORB_create(MAX_NUM_FEATURES)
keypoints1, descriptors1 = orb.detectAndCompute(img1_gray, None)
keypoints2, descriptors2 = orb.detectAndCompute(img2_gray, None)

# Match features and keep top 10%
matcher = cv2.DescriptorMatcher_create(cv2.DESCRIPTOR_MATCHER_BRUTEFORCE_HAMMING)
matches = list(matcher.match(descriptors1, descriptors2, None))

matches.sort(key=lambda x: x.distance, reverse=False)
numGoodMatches = int(len(matches) * 0.1)
matches = matches[:numGoodMatches]

# Extract locations of good matches
points1 = np.zeros((len(matches), 2), dtype=np.float32)
points2 = np.zeros((len(matches), 2), dtype=np.float32)

for i, match in enumerate(matches):
    points1[i, :] = keypoints1[match.queryIdx].pt
    points2[i, :] = keypoints2[match.trainIdx].pt

# Find homography and warp scanned image to align with original
h, mask = cv2.findHomography(points2, points1, cv2.RANSAC)
height, width, channels = img1.shape
img2_reg = cv2.warpPerspective(img2, h, (width, height))

# Show the aligned result
cv2.namedWindow("Aligned Form", cv2.WINDOW_NORMAL)
cv2.imshow("Aligned Form", img2_reg)
cv2.waitKey(0)
cv2.destroyAllWindows()