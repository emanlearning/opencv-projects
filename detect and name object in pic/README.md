# Object Detection (SSD MobileNet V2)

## Download the Model
The model files are too large for GitHub, so download them here first:

* **[Click here to download the pre-trained model](http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz)**
* *(Or download the full OpenCV Bootcamp assets zip: [opencv_bootcamp_assets_NB13.zip](https://www.dropbox.com/s/xoomeq2ids9551y/opencv_bootcamp_assets_NB13.zip?dl=1))*

## Setup
1. Install libraries:
   ```bash
   pip install opencv-python matplotlib
   ```
2. Extract the downloaded file and put `ssd_mobilenet_v2_coco_2018_03_29` inside the `models/` folder so it looks like this:
   ```text
   models/
   ├── ssd_mobilenet_v2_coco_2018_03_29.pbtxt
   └── ssd_mobilenet_v2_coco_2018_03_29/
       └── frozen_inference_graph.pb
   ```
3. Run:
   ```bash
   python main.py
   ```