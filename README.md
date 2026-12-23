# Intelligent Real-Time Face Mask Detection System

A real-time **deep learning and computer vision** system that detects whether individuals in a live webcam feed are wearing a face mask. Built using **MobileNetV2 transfer learning** in TensorFlow/Keras paired with OpenCV Haar Cascade face detection.

---

## Key Features
- **Transfer Learning Architecture:** Pre-trained `MobileNetV2` backbone (ImageNet weights) with Global Average Pooling and custom binary classification head.
- **Automated Data Augmentation:** Rotation, zoom, shifts, shear, and horizontal flip via Keras `ImageDataGenerator`.
- **Custom Dataset Collector:** Includes [`collect_images.py`](collect_images.py) for capturing labeled `with_mask` / `without_mask` samples directly from a webcam.
- **Real-Time Inference:** Live bounding-box overlay with color-coded `Mask` / `NO Mask` classification.
- **Full Documentation:** Includes technical report, code explanation PDF, and team presentation in [`docs/`](docs/).

---

## Project Structure
```text
face-mask-detection-system/
├── collect_images.py          # Webcam dataset collection script
├── face_detect.py             # MobileNetV2 training + live webcam inference
├── requirements.txt           # Python dependencies
├── docs/
│   ├── Face_Mask_Detection_Report.pdf
│   ├── Code_Explanation.pdf
│   └── Presentation.pptx
└── images/
    └── face_mask_preview.jpg
```

---

## Quick Start
```bash
pip install -r requirements.txt
python collect_images.py   # Optional: collect custom dataset into dataset/
python face_detect.py      # Train MobileNetV2 & launch live mask detector
```

---

## Author
**Mohamed Ahmed Hemida** — Mechatronics Engineering  
- GitHub: [@mhemida0](https://github.com/mhemida0)  
- LinkedIn: [linkedin.com/in/mhemida0](https://www.linkedin.com/in/mhemida0/)

