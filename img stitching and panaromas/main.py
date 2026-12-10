import cv2
import glob

# import images from dic
image = glob.glob("boat/*.jpg")

# import the pics in list
images = []

# display all images
for i in image:
    img = cv2.imread(i)
    images.append(img)
    cv2.imshow("imggg", img)
    cv2.waitKey(0)
    cv2.destroyWindow("imggg")

# stitch the images together
stitcher = cv2.Stitcher_create()
status, result = stitcher.stitch(images)

# display the panoramas(stitched image)
cv2.imshow("result", result)
cv2.waitKey(0)
cv2.destroyWindow("result")
