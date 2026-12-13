import cv2
import numpy as np
from matplotlib import pyplot as plt


def reading_images():
    filenames = ["Manarola.jpg", "Manarola_over.jpg", "Manarola_under.jpg"]
    times = np.array([1.0, 1.0, 1.0], dtype="float32")

    images = []
    for image in filenames:
        image = cv2.imread(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(image)

    return images, times

images, times = reading_images()

alignMTB = cv2.createAlignMTB()
alignMTB.process(images, images)

calibrateDebevec = cv2.createCalibrateDebevec()
responseDebevec = calibrateDebevec.process(images, times)

# x = np.arange(256, dtype=np.uint8)
# y = np.squeeze(responseDebevec)
#
# plt.figure(figsize=(30, 7))
# plt.xlim(0, 260)
# plt.grid()
# plt.plot(x,y[:, 0], "b", x, y[:, 1], "g", x, y[:, 2], "r")
# plt.show()
# if cv2.waitKey(0) == ord('q'):
#     plt.close()

mergeDebevec = cv2.createMergeDebevec()
hdrDebevec = mergeDebevec.process(images, times)


toneMapDargo = cv2.createTonemapDrago(gamma=1.0, saturation=1.0, bias=0.85)
idrDrago = toneMapDargo.process(hdrDebevec)
idrDrago = np.clip(idrDrago * 255, 0, 255).astype('uint8')
# for c in range(3):
#     idrDrago[:,:,c] = cv2.equalizeHist(idrDrago[:,:,c])
idrDrago = idrDrago * 1
plt.imshow(idrDrago);plt.axis('off');plt.title('Dargo')
plt.show()
if cv2.waitKey(0) == ord('q'):
    plt.close()

toneMapDargo = cv2.createTonemapReinhard(1.5, 0, 0, 0)
idrDrago = toneMapDargo.process(hdrDebevec)
plt.imshow(idrDrago);plt.axis('off');plt.title('Reinhard')
plt.show()
if cv2.waitKey(0) == ord('q'):
    plt.close()

toneMapDargo = cv2.createTonemapMantiuk()
idrDrago = toneMapDargo.process(hdrDebevec)
idrDrago = idrDrago
plt.imshow(idrDrago);plt.axis('off');plt.title('Mantiuk')
plt.show()
if cv2.waitKey(0) == ord('q'):
    plt.close()

toneMapdargo = cv2.createTonemap()
idrDrago = toneMapDargo.process(hdrDebevec)
plt.imshow(idrDrago);plt.axis('off');plt.title('HDR')
plt.show()
if cv2.waitKey(0) == ord('q'):
    plt.close()
