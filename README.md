# Face Spoofing Detection

**Project title:** Deep Learning-Based Intelligent System for Robust Face Spoofing Detection Using Texture Feature Measurement

## Project status

Starter folder structure only. The detection, feature extraction, model training, and evaluation pipelines are not implemented yet.

## Planned components

- `app.py` — Streamlit user interface
- `train_model.py` — model training
- `face_detection.py` — face detection utilities
- `texture_features.py` — texture feature extraction
- `preprocessing.py` — image preprocessing
- `dataset/` — locally prepared dataset (not included)
- `models/` — trained model files (not included)

## Setup

Use Python 3.11 in a virtual environment.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt and run:

```bat
venv\Scripts\activate.bat
```

## Run the starter interface

```powershell
streamlit run app.py
```

## Dataset note

No face images or datasets are included in this ZIP. Use a research dataset only after checking its license, access conditions, and academic-use requirements. Keep the dataset out of GitHub unless its terms explicitly allow redistribution.
