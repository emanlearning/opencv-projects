import cv2


img = cv2.imread("Apollo_11_Launch.jpg")

# drawing line, circle, rectangle
imageline = img.copy()
cv2.line(imageline, (400, 600), (400, 100), (250, 0 ,0), thickness=5, lineType=cv2.LINE_AA)

# draw text
imagetext = img.copy()
text = "Hey this is me Eman Gul Coding hehe"
front_face = cv2.FONT_HERSHEY_PLAIN
front_scale = 3.4
cv2.putText(imagetext, text, (100, 700), front_face, front_scale, (100, 0, 100), thickness=3, lineType=cv2.LINE_AA)


cv2.imshow("Apollo", imageline)
cv2.waitKey(0)
cv2.destroyAllWindows()

cv2.imshow("text", imagetext)
cv2.waitKey(0)
cv2.destroyAllWindows()