# PlantGuard AI — Plant Leaf Classification System

PlantGuard AI is an AI/ML leaf disease classification system built with **Python 3.11**, **TensorFlow / Keras (MobileNetV2)**, **Pillow**, **OpenCV**, and **Flask** (plus an optional **Streamlit** entry point and a Node/React live workspace).

## Trained Model Summary (Real Measured Results)
- **Architecture:** MobileNetV2 (ImageNet pretrained base + custom classification head + top 20 layers fine-tuned)
- **Dataset:** 900 real leaf photographs from `spMohanty/PlantVillage-Dataset` (`raw/color`), 150 images per class across 6 classes (`720` training / `180` validation)
- **Supported Classes:**
  1. `Apple___Apple_scab`
  2. `Apple___healthy`
  3. `Potato___Late_blight`
  4. `Potato___healthy`
  5. `Tomato___Early_blight`
  6. `Tomato___healthy`
- **Measured Validation Accuracy:** **98.89%** (178 / 180 unseen validation images)
- **Measured Validation Loss:** **0.0630**

## Project Structure
- `download_dataset.py` — Downloads and verifies 900 PlantVillage leaf images into `dataset/train` and `dataset/val`.
- `train.py` — Trains MobileNetV2 with data augmentation, evaluates accuracy and confusion matrix, and saves `model/plant_model.keras`, `model/class_names.json`, `model/training_history.json`, and `model/evaluation_results.json`.
- `predict.py` — Validates JPG/JPEG/PNG images via Pillow and OpenCV, preprocesses to `224x224` RGB, runs `model.predict()`, and detects low-confidence out-of-scope warnings.
- `app.py` — Standalone Flask server serving `templates/index.html`, `static/style.css`, `static/script.js`, `/api/predict`, and `/api/model-info`.
- `streamlit_app.py` — Alternative Streamlit Community Cloud interface.
- `disease_knowledge.json` — Verified pathology descriptions, treatment steps, and prevention tips.
- `PlantGuardAI_Colab_Training.ipynb` — Google Colab notebook for training or expanding to additional PlantVillage classes.
- `PROJECT_DOCUMENTATION.md` — Complete 17-section College Engineering Mini-Project report.

## Beginner Local Installation (Python 3.11)
```bash
cd PlantGuardAI
python3.11 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Run Prediction on a Single Image (CLI)
```bash
python predict.py dataset/val/Tomato___Early_blight/<image_name>.JPG
```

### Start the Standalone Flask Web App
```bash
python app.py
# Open http://localhost:7860
```

### Retrain From Scratch (Optional)
The model is already trained and saved inside `model/`. To retrain from scratch:
```bash
python download_dataset.py
python train.py
```

## Free Cloud Deployment

### Option A: Hugging Face Spaces (Recommended for TensorFlow)
TensorFlow CPU requires ~700 MB of dependencies, which exceeds serverless limits on platforms like Vercel. **Hugging Face Spaces** gives 16 GB RAM for free:
1. Create a new Space on Hugging Face and select **Docker** as the Space SDK.
2. Upload the entire `PlantGuardAI/` directory contents (including `Dockerfile`, `requirements.txt`, `app.py`, `predict.py`, `disease_knowledge.json`, `templates/`, `static/`, and `model/`). Note: do not upload `dataset/` unless desired—the trained `model/plant_model.keras` is already saved!
3. Hugging Face automatically builds `Dockerfile` and runs:
   `gunicorn --bind 0.0.0.0:7860 --workers 1 --timeout 120 app:app`

### Option B: Streamlit Community Cloud
1. Push `PlantGuardAI/` (ensure `model/plant_model.keras` and `model/class_names.json` are committed; use Git LFS if needed, though `plant_model.keras` is compact enough for standard Git).
2. In Streamlit Community Cloud, click **New app**, choose `streamlit_app.py`, open **Advanced settings**, and select **Python 3.11**.
3. Deploy.

## Accuracy & Safety Notice
Model confidence is the softmax probability over the 6 supported classes—it is **not** guaranteed diagnostic accuracy. Photographs of unsupported crops, severe shadows, or cluttered field backgrounds may produce incorrect labels or trigger the low-confidence warning. Always confirm findings with an agricultural expert before applying chemical treatments.
