<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0d1117,45:238636,100:1f6feb&height=230&section=header&text=Computer%20Vision%20Pipeline&fontSize=48&fontColor=ffffff&fontAlignY=38&animation=fadeIn&desc=Classical%20Image%20Processing%20%E2%86%92%20YuNet%20Faces%20%E2%86%92%20YOLOv8n%20Objects&descSize=19&descAlignY=60" alt="Computer Vision Pipeline banner" width="100%"/>

<a href="https://github.com/RENSEE-GAJIPARA"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&duration=3200&pause=900&color=58A6FF&center=true&vCenter=true&width=760&height=48&lines=Morphology+%C2%B7+Bitwise+Masks+%C2%B7+Histograms;Face+detection+with+YuNet+%2B+5+landmarks;Object+detection+with+YOLOv8n+(80+COCO+classes);Real-time+face+%2B+object+pipeline+at+~13+FPS+on+CPU" alt="Typing animation"/></a>

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Ultralytics](https://img.shields.io/badge/YOLOv8-Ultralytics-00B7C7?style=for-the-badge)
![PyTorch](https://img.shields.io/badge/PyTorch-inference-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-array%20maths-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-plots-11557C?style=for-the-badge)

[![Watch integrated demo](https://img.shields.io/badge/%E2%96%B6%20Watch-Integrated%20Demo-238636?style=flat-square)](webcam_output/live_integreted_detections.mp4)
[![Watch YOLO demo](https://img.shields.io/badge/%E2%96%B6%20Watch-Live%20YOLO%20Demo-1f6feb?style=flat-square)](webcam_output/live_yolo_detections.mp4)
[![Open notebook](https://img.shields.io/badge/Open-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](notebook/CV_PR.ipynb)
[![HTML export](https://img.shields.io/badge/View-HTML%20Report-E34F26?style=flat-square&logo=html5&logoColor=white)](CV_PR.html)

**Author: RENSEE GAJIPARA**

</div>

---

## Table of Contents

[Overview](#overview) · [Live Demos](#live-demos) · [Key Results](#key-results) · [Task 1: Morphology](#task-1--morphological-operations) · [Task 2: Bitwise and Histograms](#task-2--bitwise-operations-and-histograms) · [Task 3: Face Detection](#task-3--face-detection-with-yunet) · [Task 4: Object Detection](#task-4--object-detection-with-yolov8n) · [Task 5: Integrated Pipeline](#task-5--integrated-pipeline) · [Tech Stack](#tech-stack) · [Project Structure](#project-structure) · [Getting Started](#getting-started) · [Limitations](#limitations-and-next-steps) · [Author](#author)

---

## Overview

This project builds a low-cost computer-vision pipeline in a single Jupyter notebook. **Cheap classical operations** (morphology, bitwise masking, histograms) clean and diagnose each frame, and then **two deep-learning detectors** run side by side on the same frame:

| Detector | Finds | Output | Drawn in |
|---|---|---|---|
| **YuNet** (`cv2.FaceDetectorYN`, OpenCV 5) | Faces | Box, 5 landmarks, confidence | Green |
| **YOLOv8n** (Ultralytics, COCO) | 80 object classes | Box, class, confidence | Red |

<div align="center">
<img src="assets/pipeline_flow.svg" alt="Animated pipeline diagram" width="100%"/>
</div>

Practical project (PR) for **Red & White Skill Education, Deep Learning**. Everything runs on a plain CPU; a GPU or Apple MPS is used automatically when available.

---

## Live Demos

Real webcam recordings from the notebook. Click a preview to open the full video.

<table align="center">
  <tr>
    <td align="center" width="50%">
      <a href="webcam_output/live_integreted_detections.mp4"><img src="assets/demo_integrated.gif" alt="Integrated YuNet + YOLO live demo" width="100%"/></a>
      <br/><b>Integrated pipeline</b> (YuNet green, YOLO red)
      <br/><a href="webcam_output/live_integreted_detections.mp4">&#9654; Watch the full video</a>
    </td>
    <td align="center" width="50%">
      <a href="webcam_output/live_yolo_detections.mp4"><img src="assets/demo_yolo.gif" alt="Live YOLO demo" width="100%"/></a>
      <br/><b>Live YOLOv8n object detection</b>
      <br/><a href="webcam_output/live_yolo_detections.mp4">&#9654; Watch the full video</a>
    </td>
  </tr>
</table>

<div align="center">
<img src="plots/live_face_detection.png" alt="Live YuNet face detection with landmarks" width="80%"/>
<br/><sub>Live YuNet face detection: green box, 5 colour-coded landmarks and a 95.0% confidence score.</sub>
</div>

---

## Key Results

All numbers come from the runs in [`notebook/CV_PR.ipynb`](notebook/CV_PR.ipynb) (device: CPU).

| Area | Result |
|---|---|
| Best morphology kernel | **CROSS / ELLIPSE 3×3**, 0.14% pixel error after opening then closing, against 11.05% for RECT 9×9 |
| Brightness boost (`alpha=1.5, beta=+30`) | Mean intensity 139.8 → 209.2, with **26.85%** of pixels clipped at 255 |
| YuNet on the street scene | **6 faces** found at `score_threshold = 0.9` |
| YOLOv8n on 4 static images | Street 11 · Group photo 12 · Fruit 3 · Desk items 2 detections |
| Most frequent classes (static images) | `person` 19 · `orange` 3 · `car` 2 · `traffic light`, `bus`, `sports ball`, `clock` 1 each |
| Integrated live pipeline | About **13 FPS** on CPU (YuNet and YOLOv8n together) |

---

## Task 1 &#8212; Morphological Operations

Erosion shrinks white regions, dilation grows them, **opening** (erode then dilate) removes small bright noise, and **closing** (dilate then erode) fills small holes. A synthetic noisy image with a known clean answer was used to score every kernel shape and size.

<div align="center">
<img src="assets/morphology_sweep.gif" alt="Animated kernel shape and size sweep" width="92%"/>
</div>

<table>
  <tr>
    <td width="50%"><img src="plots/morphology_operations.png" alt="Erosion, dilation, opening, closing"/></td>
    <td width="50%"><img src="plots/morphology_grid.png" alt="Kernel shape by size grid"/></td>
  </tr>
  <tr>
    <td align="center"><sub>The four operations on a binarised baboon image (5×5 kernel)</sub></td>
    <td align="center"><sub>Opening then closing: RECT / ELLIPSE / CROSS at 3, 5 and 9 pixels</sub></td>
  </tr>
</table>

**Takeaway:** use the *smallest* kernel that is larger than the noise. Error grows with kernel size because a large kernel erodes the object's own outline.

---

## Task 2 &#8212; Bitwise Operations and Histograms

<div align="center">
<img src="assets/bitwise_demo.gif" alt="Animated bitwise AND, OR, XOR, NOT" width="100%"/>
</div>

<table>
  <tr>
    <td width="50%"><img src="plots/bitwise_operations.png" alt="Bitwise operations on two masks"/></td>
    <td width="50%"><img src="plots/masked_overlay.png" alt="ROI extraction and watermarking"/></td>
  </tr>
  <tr>
    <td align="center"><sub>AND, OR, XOR and NOT on two binary masks</sub></td>
    <td align="center"><sub>Applied use: circular ROI extraction and logo watermarking</sub></td>
  </tr>
</table>

A histogram is the cheap way to tell whether a frame is under-exposed, over-exposed or washed out. Brightness and contrast follow `new_pixel = alpha × pixel + beta`, and the animation below sweeps both while the histogram updates live.

<div align="center">
<img src="assets/brightness_sweep.gif" alt="Animated brightness and contrast sweep with live histogram" width="92%"/>
</div>

<table>
  <tr>
    <td width="50%"><img src="plots/histogram_gray_color.png" alt="Grayscale and per-channel histograms"/></td>
    <td width="50%"><img src="plots/brightness_contrast.png" alt="Original, brighter and darker versions"/></td>
  </tr>
  <tr>
    <td align="center"><sub>Grayscale and per-channel B, G, R histograms</sub></td>
    <td align="center"><sub>Brighter and darker versions (clipping at 255 loses detail for good)</sub></td>
  </tr>
</table>

---

## Task 3 &#8212; Face Detection with YuNet

[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) is a compact CNN face detector (the ONNX file is about 0.2 MB) that ships with OpenCV through `cv2.FaceDetectorYN`. Each detection is one row of 15 numbers: the box `(x, y, w, h)`, **5 landmarks** (both eyes, nose, both mouth corners) and a **confidence score**.

```python
detector = cv2.FaceDetectorYN_create(yunet_path, "", (320, 320), score_threshold=0.9)

def detect_faces(img, det=detector):
    img_h, img_w = img.shape[:2]
    det.setInputSize((img_w, img_h))        # must match every image / frame
    _, faces = det.detect(img)
    return faces if faces is not None else np.empty((0, 15), np.float32)
```

* **Threshold trade-off:** a lower `score_threshold` recovers partly hidden or dim faces; a higher one gives fewer false alarms. Security cameras favour about 0.9, offline photo tagging favours 0.5 to 0.7.
* The live webcam loop (see the screenshot in [Live Demos](#live-demos)) draws the face count and confidence on every frame; press **`q`** to stop.

---

## Task 4 &#8212; Object Detection with YOLOv8n

A pretrained **YOLOv8-Nano** (3.2 M parameters, 80 COCO classes) is run on static images and on the live webcam stream with `conf = 0.25` and `iou = 0.7`.

<div align="center">
<img src="plots/yolo_detections.png" alt="YOLOv8n detections on four images" width="78%"/>
</div>

<table>
  <tr>
    <td width="55%"><img src="plots/yolo_class_summary.png" alt="Detections per COCO class"/></td>
    <td width="45%" valign="top">
      <b>What the summary shows</b>
      <ul>
        <li><code>person</code> dominates (19 detections) because the street and group photos are full of people.</li>
        <li>Crowded scenes are the weak spot: only 12 people are found in the group photo, because bodies overlap.</li>
        <li>On the desk photo a round white object is labelled <code>sports ball</code> and a small button <code>clock</code>, since pens and lighters are not COCO classes.</li>
        <li>In the live video a wall switch panel is sometimes labelled <code>keyboard</code>.</li>
      </ul>
    </td>
  </tr>
</table>

<details>
<summary><b>How YOLO works, in short (click to expand)</b></summary>

* **Single stage:** the whole image goes through one network in a single pass; grid cells at three scales (strides 8, 16, 32) regress boxes and class scores directly.
* **Non-Max Suppression:** overlapping candidates are merged. In Ultralytics the `iou` argument is the NMS threshold, so a *low* value suppresses aggressively and a *high* value lets duplicate boxes through. `conf` removes weak candidates first.
* **Model size:** `yolov8n` is the right choice for real-time CPU work; the larger `s`, `m`, `l`, `x` variants trade speed for accuracy.

</details>

---

## Task 5 &#8212; Integrated Pipeline

Both detectors run on **the same raw frame**. YOLO boxes are drawn in red, YuNet faces and landmarks in green, and a running FPS counter is overlaid. Press **`Esc`** to stop.

<div align="center">
<a href="webcam_output/live_integreted_detections.mp4"><img src="assets/demo_integrated.gif" alt="Integrated pipeline demo" width="55%"/></a>
<br/><a href="webcam_output/live_integreted_detections.mp4">&#9654; Watch the full integrated demo</a>
</div>

* Faces are found at about 92 to 95% confidence while YOLO labels people, phones and scissors at the same time.
* Speed is about **13 FPS on CPU** with both detectors on every frame. YOLOv8n is the heavier of the two, so it sets the frame rate.
* **Deployment idea:** on an edge device keep `yolov8n` with a smaller input size and a higher YuNet threshold; on a GPU server try larger YOLO variants and a lower face threshold.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.12 |
| Computer vision | OpenCV 5.0 (`opencv-python`, `opencv-contrib-python`) |
| Deep learning | Ultralytics YOLOv8, PyTorch, YuNet (ONNX) |
| Numerics and plots | NumPy, Matplotlib |
| Environment | Jupyter Notebook, virtual environment `.venv312` |

---

## Project Structure

```text
PR2/
├── README.md
├── requirements.txt
├── CV_PR.html                  # HTML export of the executed notebook
├── notebook/
│   └── CV_PR.ipynb             # all five tasks
├── data/
│   ├── images/                 # sample photos used by the notebook
│   └── models/                 # yolov8n.pt, face_detection_yunet_2023mar.onnx
├── plots/                      # figures saved by the notebook
├── webcam_output/              # live_yolo_detections.mp4, live_integreted_detections.mp4
└── assets/                     # README animations (GIFs and SVG)
```

---

## Getting Started

**1. Clone and create an environment (Windows PowerShell)**

```powershell
git clone https://github.com/RENSEE-GAJIPARA/<your-repository-name>.git
cd <your-repository-name>
python -m venv .venv312
.venv312\Scripts\activate
pip install -r requirements.txt
```

**2. Add the two model files to `data/models/`**

| Model | Download |
|---|---|
| YuNet face detector | [`face_detection_yunet_2023mar.onnx`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) (OpenCV Zoo) |
| YOLOv8-Nano | [`yolov8n.pt`](https://github.com/ultralytics/assets/releases) (Ultralytics, run `YOLO("yolov8n.pt")` once to download) |

**3. Launch the notebook from the `notebook/` folder** (it reads `../data/...` and writes `../plots/...`)

```powershell
cd notebook
jupyter notebook CV_PR.ipynb
```

**Controls:** `q` stops the live face and YOLO cells, `Esc` stops the integrated pipeline. The webcam cells use `cv2.VideoCapture(0)`; change the index if you have several cameras.

---

## Limitations and Next Steps

* YOLOv8n only knows the **80 COCO classes** and can mislabel unusual objects or heavily overlapping people.
* Frame rate depends on the CPU; the integrated pipeline is about 13 FPS here. Detecting every second frame or lowering `imgsz` would raise it.
* Possible extensions: run YuNet only inside YOLO `person` boxes, add tracking between frames, apply morphological clean-up automatically when a noise check fails, and export the detectors to ONNX for edge devices.

---

## Acknowledgements

[OpenCV](https://opencv.org/) and [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (YuNet) · [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv8) · the COCO dataset · Red & White Skill Education for the practical brief. Model licences: YuNet is MIT, Ultralytics YOLOv8 is AGPL-3.0.

---

## Author

<div align="center">

### RENSEE GAJIPARA
**B.Tech, Artificial Intelligence and Data Science** · SCET, Surat 
<br/>Open to data science and AI/ML internships

[![GitHub](https://img.shields.io/badge/GitHub-RENSEE--GAJIPARA-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/RENSEE-GAJIPARA)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-rensee--gajipara-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/rensee-gajipara)
[![Gmail](https://img.shields.io/badge/Gmail-renseegajipara%40gmail.com-EA4335?style=for-the-badge&logo=gmail&logoColor=white)](mailto:renseegajipara@gmail.com)

If this project helped you, a star on the repository is appreciated.

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1f6feb,55:238636,100:0d1117&height=120&section=footer" alt="footer" width="100%"/>

</div>
