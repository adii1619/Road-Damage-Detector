# Automated Road Damage Detection (Pothole Detection)

A Digital Image Processing (DIP) term project that combines **classical image preprocessing (OpenCV)** with a **custom-trained YOLO26s deep learning model** to detect and localize road potholes through an interactive **Streamlit** web interface.

---

## Project Overview

Manual road surface inspection is slow, labor-intensive, and prone to human error. This system automates pothole detection from standard road images by allowing users to upload images locally, adjust detection confidence thresholds in real time, and inspect bounding-box localizations and counts.

### Key Highlights

- **100% Python Pipeline:** From dataset training in the cloud (Kaggle) to local web deployment (Streamlit).
- **Custom-Trained Model:** Fine-tuned `yolo26s.pt` (20.3 MB) trained for 50 epochs on an NVIDIA Tesla T4 GPU.
- **Interactive Local UI:** Clean Streamlit interface supporting local image uploads (`JPG`, `JPEG`, `PNG`), adjustable confidence threshold slider, and instant visual annotations.
- **DIP Integration:** Designed to pair with OpenCV preprocessing (CLAHE in LAB color space and Bilateral Filtering) to improve low-contrast and shadow-affected pothole edges before inference.

---

## Dataset

- **Source:** [Pothole Detection Dataset: YOLOv11 Optimized](https://www.kaggle.com/datasets/muskanverma24/pothole-detection-dataset-yolov11-optimized) (`muskanverma24/pothole-detection-dataset-yolov11-optimized`)
- **Total Images:** 3,940 road images
- **Class:** `pothole`
- **Dataset Split:**
  - **Training:** 3,345 images
  - **Validation:** 397 images (973 pothole instances)
  - **Testing:** 198 images

---

## Model and Training Configuration

| Parameter | Value |
| :--- | :--- |
| **Base Architecture** | Ultralytics YOLO26s (`yolo26s.pt`, 9.47M fused parameters) |
| **Training Platform** | Kaggle Notebooks (NVIDIA Tesla T4, 15 GB VRAM) |
| **Epochs** | 50 (approximately 45 minutes / 0.747 hours) |
| **Image Size (`imgsz`)** | 640 × 640 |
| **Batch Size** | 32 |
| **Final Weights Size** | 20.3 MB (`best.pt`) |

### Validation Performance

The model was evaluated on 397 validation images containing 973 pothole instances.

| Metric | Score |
| :--- | :--- |
| **Precision (Box P)** | `0.896` (89.6%) |
| **Recall (Box R)** | `0.872` (87.2%) |
| **mAP@50** | `0.921` (92.1%) |
| **mAP@50-95** | `0.667` (66.7%) |
| **Inference Speed (GPU)** | `4.6 ms` per image |

---

## Project Structure

```text
pothole-detection/
├── venv/              # Python virtual environment
├── best.pt            # Custom-trained YOLO26s model weights
├── app.py             # Streamlit web application
└── README.md          # Project documentation
```

---

## Technology Stack

- **Language:** Python 3.10+
- **Deep Learning:** Ultralytics (YOLO26s), PyTorch
- **Digital Image Processing:** OpenCV (`opencv-python`), NumPy, Pillow
- **Web Interface:** Streamlit
- **Training Environment:** Kaggle Notebooks (CUDA / Tesla T4)
- **Local IDE:** Visual Studio Code (Windows 10)

---

## How to Run Locally

### 1. Create and Activate a Virtual Environment

Open the terminal inside the `pothole-detection/` folder and run:

```powershell
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies

```powershell
pip install ultralytics opencv-python streamlit pillow
```

### 3. Launch the Streamlit Application

Ensure `best.pt` is placed in the root of `pothole-detection/`, then run:

```powershell
streamlit run app.py
```

### 4. Use the Application

1. Open the local URL shown in the terminal (default: `http://localhost:8501`).
2. Click **Browse files** to upload a road image (`.jpg`, `.jpeg`, or `.png`).
3. Adjust the **Confidence Threshold** slider as needed.
4. Click **Detect Potholes** to view the annotated output image and pothole count.

---

## Author

**Adeel Hayat S014**  
**Hamza Abdullah S042**  
BS Computer Science Student (7th Semester) — University of Sargodha  
Course: Digital Image Processing (Term Project)
Professor: **Dr. Muhammad Hussam**