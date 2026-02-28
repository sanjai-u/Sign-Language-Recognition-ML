# Real-Time Sign Language Recognition System

A real-time Sign Language Recognition system built using **MediaPipe**, **Machine Learning**, and **Flask**, capable of detecting hand gestures and classifying alphabet signs (A–Z) with high accuracy.

---

# Project Overview

This project detects hand landmarks using MediaPipe and classifies sign language alphabets using a trained RandomForest machine learning model.

The system performs:

- Real-time hand tracking
- Landmark normalization (position & scale invariant)
- Alphabet classification (A–Z)
- Prediction smoothing using majority voting
- Web-based live streaming interface

---

## System Architecture

```mermaid
flowchart TD

    Start([Start]) --> Capture[Capture Frame from Webcam]

    Capture --> RGB[Convert Frame to RGB]

    RGB --> Detect[MediaPipe Hand Detection]

    Detect --> Decision{Hand Detected?}

    Decision -- No --> Capture

    Decision -- Yes --> Extract[Extract 21 Hand Landmarks]

    Extract --> Normalize[Normalize Landmarks (Wrist-based Scaling)]

    Normalize --> Features[Create 42-Feature Vector]

    Features --> Predict[RandomForest Classifier Prediction]

    Predict --> Smooth[Prediction Smoothing (Majority Voting)]

    Smooth --> Display[Display Result in Flask Web Interface]

    Display --> Capture
```

# Pipeline:

1. Webcam Capture  
2. Hand Landmark Detection (MediaPipe)  
3. Landmark Normalization  
4. Feature Extraction (42 features)  
5. RandomForest Classification  
6. Live Web Display (Flask)

---

# Tech Stack

| Technology | Purpose |
|------------|----------|
| Python | Core language |
| OpenCV | Video capture & rendering |
| MediaPipe | Hand landmark detection |
| Scikit-learn | Machine learning model |
| Flask | Web interface |
| NumPy | Feature normalization |
| Bootstrap | Professional UI styling |

---

# Model Details

- Algorithm: **RandomForestClassifier**
- Features: 21 hand landmarks (x, y) → normalized
- Total Features: 42
- Accuracy: ~99% (on test dataset)
- Prediction Stabilization: Majority voting buffer

---

## 📂 Project Structure

sign-to-speech
│
├── app.py # Main Flask app
├── collect_data.py # Dataset collection script
├── train_model.py # Model training script
│
├── static/
│ └── guide.png # ASL reference image
│
├── templates/
│ └── index.html # Web UI
│
└── requirements.txt


---

## Installation & Setup

# Clone Repository

git clone https://github.com/sanjai-u/Sign-Language-Recognition-ML.git
cd Sign-Language-Recognition-ML 

## Create Virtual Environment
  python3.10 -m venv venv
  source venv/bin/activate

### Install Dependencies
pip install -r requirements.txt

#### Run Application
python app.py

Open in Browser
http://127.0.0.1:5000

# Dataset Collection 

To collect custom training data:
        python collect_data.py

Then train model:
        python train_model.py


## License

This project is licensed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.