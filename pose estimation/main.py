import cv2
import matplotlib.pyplot as plt
import os

# import the module
protoFile   = "pose_deploy_linevec_faster_4_stages.prototxt"
weightsFile = os.path.join("../model", "pose_iter_160000.caffemodel")

# number the joints
nPoints = 15
POSE_PAIRS = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],
    [1, 5],
    [5, 6],
    [6, 7],
    [1, 14],
    [14, 8],
    [8, 9],
    [9, 10],
    [14, 11],
    [11, 12],
    [12, 13],
]
net = cv2.dnn.readNetFromCaffe(protoFile, weightsFile)

# read the im
im = cv2.imread("Tiger_Woods_crop.png")
im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

# measure the size
inwidth = im.shape[1]
inheight = im.shape[0]

plt.imshow(im);plt.axis('off');plt.show()

# convert the img to blob
netinputsize = (368, 368)
inpBlob = cv2.dnn.blobFromImage(im, 1 / 255.0, netinputsize, swapRB=True, crop=False)
net.setInput(inpBlob)
output = net.forward()

# show the points where it detect the joints
plt.figure(figsize = (10, 6))
for i in range(nPoints):
    probMap = output[0, i, :, :]
    displayMap = cv2.resize(probMap, (inwidth, inheight), interpolation=cv2.INTER_LINEAR)
    # plt.subplot(2,8,i+1); plt.imshow(displayMap, cmap="jet"); plt.axis('off'); plt.show()

# measure it in xscale and yscale
scaleX = inwidth / output.shape[3]
scaleY = inheight / output.shape[2]

threshold = 0.5
points = []

# find the exact loc for perfect points and point them out
for i in range(nPoints):
    probMap = output[0, i, :, :]
    minVal, prob, minLoc, point = cv2.minMaxLoc(probMap)
    # measrue them so they are shown exacty as same on the img
    x = scaleX * point[0]
    y = scaleY * point[1]
    # if it is more then treshold values its shown
    if prob > threshold:
        points.append((int(x), int(y)))
    else:
        points.append(None)

# copies are made
imPoints = im.copy()
imSkeleton = im.copy()

# show the points where the joints are and circle then
for i, p in enumerate(points):
    cv2.circle(imPoints, p, 8, (0, 0, 255), thickness=1 , lineType=cv2.FILLED)
    cv2.putText(imPoints, "{}".format(i), p, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

for pair in POSE_PAIRS:
    partA = pair[0]
    partB = pair[1]

    if points[partA] and points[partB]:
        cv2.line(imSkeleton, points[partA], points[partB], (0, 0, 255), 2)
        cv2.circle(imSkeleton, points[partB], 8, (255, 0, 0), 2)

# show the imgs
# plt.figure(figsize = (10, 6))
plt.imshow(imPoints);plt.axis('off');plt.title("points");plt.show()
plt.imshow(imSkeleton);plt.axis('off');plt.title("linee");plt.show()