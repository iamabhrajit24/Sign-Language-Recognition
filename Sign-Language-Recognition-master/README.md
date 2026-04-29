# 🖐️ Sign Language Recognition

A **real-time Sign Language Recognition (SLR) system** that uses a webcam to detect hand gestures and translate them into **American Sign Language (ASL) alphabet letters** (A–Y, excluding J & Z which require motion).

## ✨ Features

- ✅ **Real-time hand detection** using MediaPipe
- ✅ **3 app modes**: Desktop, Smart Dual-Hand, Web UI
- ✅ **Text-to-Speech** support
- ✅ **TensorFlow Lite** for fast inference
- ✅ **Customizable model training**
- ✅ **Stabilization system** for accurate recognition

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **Python** | Main language |
| **OpenCV** (cv2) | Image processing |
| **MediaPipe** | Hand tracking & landmarks |
| **TensorFlow/Keras** | ML framework |
| **TensorFlow Lite** | Model inference |
| **Streamlit** | Web UI |
| **pyttsx3** | Text-to-speech |

---

## 📁 Project Structure

```
Sign-Language-Recognition/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
├── app.py                             # Classic desktop app entry point
├── smart_app_v2.py                    # Smart dual-hand app
├── web_app.py                         # Streamlit web UI
├── train.py                           # Model training script
├── resources/                         # UI background images
│   └── background.png
├── slr/
│   ├── __init__.py
│   ├── main.py                        # Core recognition loop
│   ├── model/
│   │   ├── __init__.py
│   │   ├── classifier.py              # TFLite inference wrapper
│   │   ├── slr_model.tflite           # Optimized model (inference)
│   │   ├── slr_model.hdf5             # Keras model (training)
│   │   ├── keypoint.csv               # Training dataset
│   │   └── label.csv                  # 24 class labels (A–Y)
│   └── utils/
│       ├── __init__.py
│       ├── args.py                    # CLI argument parsing
│       ├── cvfpscalc.py               # FPS counter
│       ├── draw_debug.py              # Drawing overlays
│       ├── landmarks.py               # MediaPipe rendering
│       ├── logging.py                 # Keypoint logging
│       └── pre_process.py             # Landmark normalization
└── venv/                              # Virtual environment (not uploaded)
```

---

## 🚀 Quick Start

### 1. **Clone Repository**
```bash
git clone https://github.com/YOUR-USERNAME/Sign-Language-Recognition.git
cd Sign-Language-Recognition
```

### 2. **Create Virtual Environment**
```bash
python -m venv venv
```

### 3. **Activate Virtual Environment**

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 4. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 5. **Run the App**

**Desktop App:**
```bash
python app.py
```

**Smart Dual-Hand App:**
```bash
python smart_app_v2.py
```

**Web UI (Streamlit):**
```bash
streamlit run web_app.py
```

---

## 🎮 How to Use

### **App 1: Classic Desktop App** (`app.py`)
- Press **`0`** → Prediction Mode (recognize signs)
- Press **`1`** → Logging Mode (record keypoints for training)
- Press **`ESC`** → Exit

### **App 2: Smart Dual-Hand App** (`smart_app_v2.py`) ⭐
- **RIGHT hand** = Spell letters (A–Y) → builds a sentence
- **LEFT hand** = Word shortcuts (e.g., A→"Hello", B→"Yes")
- Press **`S`** → Speak sentence
- Press **`C`** → Clear sentence
- Press **`Space`** → Add space
- Press **`Backspace`** → Delete
- Press **`ESC`** → Exit

### **App 3: Web UI** (`web_app.py`)
- Browser-based interface
- Toggle camera with checkbox
- View live predictions
- Speak & clear buttons

---

## 🧠 Model Architecture

```
Input(42) → Dropout(0.2) → Dense(20, ReLU) → Dropout(0.4) → Dense(10, ReLU) → Dense(24, Softmax)
```

- **Input**: 21 hand landmarks × 2 coordinates (x, y) = 42 features
- **Output**: 24 ASL letters (A–Y)
- **Framework**: TensorFlow/Keras
- **Training**: 75/25 split, 50 epochs, Adam optimizer
- **Inference**: TensorFlow Lite model for fast prediction

---

## 📊 Dataset

The dataset is stored in `slr/model/keypoint.csv`:
- **Format**: `label, x1, y1, x2, y2, ..., x21, y21`
- **Classes**: 24 (A–Y, excluding J & Z)
- **Samples**: 100+ per letter (can be expanded)

**To add new gesture data:**
1. Run `app.py` in Logging Mode (`1`)
2. Perform the gesture
3. New keypoints are appended to `keypoint.csv`

---

## 🎓 Training Custom Model

To train with your own dataset:

```bash
python train.py
```

**Before training:**
1. Collect gesture data using `app.py` (Logging Mode)
2. Update `dataset_path` in `train.py` if needed
3. Ensure `keypoint.csv` has sufficient samples

**Output:**
- `slr/model/slr_model.hdf5` (Keras format)
- `slr/model/slr_model.tflite` (TensorFlow Lite format)

---

## ⚙️ Configuration

Edit `slr/utils/args.py` for model parameters:
- `--device` → Camera device ID (default: 0)
- `--width` → Frame width (default: 640)
- `--height` → Frame height (default: 480)
- `--max_num_hands` → Max hands to detect (default: 2)
- `--min_detection_confidence` → Hand detection threshold (default: 0.5)
- `--min_tracking_confidence` → Tracking confidence (default: 0.5)
- `--mode` → Operating mode (default: 0)
- `--use_brect` → Draw bounding rectangle (default: True)

---

## 🐛 Troubleshooting

| Issue | Solution |
|---|---|
| **Camera not opening** | Check device ID in code, try `--device 1` |
| **"ModuleNotFoundError"** | Run `pip install -r requirements.txt` |
| **Low prediction accuracy** | Train with more gesture samples using Logging Mode |
| **TFLite model not found** | Run `train.py` to generate the model |
| **Slow performance** | Reduce frame size or use Streamlit (frame skipping) |

---

## 📝 Requirements

Python 3.8+

All packages listed in `requirements.txt`:
```
opencv-python==4.8.1.78
mediapipe==0.10.9
tensorflow==2.15.0
scikit-learn==1.3.2
python-dotenv==1.0.0
pyttsx3==2.90
streamlit==1.28.1
numpy==1.24.3
pyautogui==0.9.53
```

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the MIT License.

---

## 👨‍💻 Author

Created as a Mini Project for Sign Language Recognition

---

## 🙏 Acknowledgments

- **MediaPipe** - Hand detection framework
- **TensorFlow** - ML framework
- **OpenCV** - Computer vision library
- **Streamlit** - Web UI framework

---

## 📞 Support

For issues or questions:
1. Check [Troubleshooting](#-troubleshooting) section
2. Open an [Issue](https://github.com/YOUR-USERNAME/Sign-Language-Recognition/issues)
3. Start a [Discussion](https://github.com/YOUR-USERNAME/Sign-Language-Recognition/discussions)

---

**Happy signing! 🖐️**
