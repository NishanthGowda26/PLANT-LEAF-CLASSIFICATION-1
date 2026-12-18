# PlantGuard AI – Plant Leaf Classification System
## College Engineering Mini-Project Documentation

---

### 1. Abstract
Agricultural crop losses caused by foliar fungal and oomycete diseases significantly reduce harvest yields and farmer income. Manual scouting relies on domain experts and is difficult to scale consistently across rural regions. **PlantGuard AI** is an automated plant leaf disease classification web application built with Python 3.11, TensorFlow/Keras, OpenCV, Pillow, and Flask. Using transfer learning with **MobileNetV2** pretrained on ImageNet and fine-tuned on a curated, balanced subset of 900 real leaf images from the PlantVillage repository (covering 6 classes across Apple, Potato, and Tomato), the system validates uploaded photographs, computes genuine softmax class probabilities, flags low-confidence out-of-scope inputs, and presents practical treatment and prevention recommendations. On an independent 180-image validation set, the trained model achieved **98.89% validation accuracy** and **0.0630 categorical cross-entropy loss**.

---

### 2. Introduction
Early detection of plant diseases is critical for targeted crop protection and minimizing excessive pesticide application. Advances in Convolutional Neural Networks (CNNs) enable lightweight vision models to recognize subtle leaf symptoms—such as concentric Alternaria rings, water-soaked Phytophthora blight patches, and velvety Venturia scab lesions—directly from RGB photographs. PlantGuard AI demonstrates how an efficient depthwise-separable CNN (MobileNetV2) can be trained on modest CPU hardware and deployed as an accessible web tool for students, growers, and agricultural learners.

---

### 3. Problem Statement
Farmers and home growers often struggle to distinguish between healthy foliage, early fungal infections, and overlapping blight symptoms across crop species. Generic classification demos frequently fabricate confidence numbers or fail to warn users when an uploaded photograph falls outside the model's training distribution. There is a need for an honest, lightweight, beginner-friendly AI system that performs real image validation, runs genuine neural-network inference, reports calibrated probabilities transparently, and advises expert confirmation before chemical intervention.

---

### 4. Objectives
1. Curate a verified, balanced dataset of real plant leaf photographs with ground-truth labels across healthy and diseased categories.
2. Build an image validation and preprocessing pipeline using Pillow and OpenCV (`224 × 224` RGB normalization).
3. Train and fine-tune a MobileNetV2 transfer learning classifier in TensorFlow/Keras and evaluate it using validation accuracy, precision, recall, F1-score, and a confusion matrix.
4. Save reusable model artifacts (`plant_model.keras`, `class_names.json`, `training_history.json`, `evaluation_results.json`) so predictions run without retraining.
5. Deliver a responsive web interface displaying species name, disease status, real confidence %, treatment steps, prevention tips, session history, and out-of-scope warnings.

---

### 5. Existing System
- **Manual Visual Inspection:** Time-consuming, requires trained plant pathologists, and prone to human fatigue or misdiagnosis.
- **Heavyweight Deep Models (e.g., VGG-16 / ResNet-152):** High parameter counts (>50M–138M weights) require expensive GPU servers and long inference latency, making free student hosting difficult.
- **Opaque Demos:** Many beginner templates return random numbers or omit out-of-distribution checks, misleading users when non-leaf or unsupported crop images are uploaded.

---

### 6. Proposed System
PlantGuard AI introduces a structured, lightweight workflow:
1. Strict file validation (JPG/JPEG/PNG header verification, minimum dimensions, blank-frame rejection, EXIF orientation correction, and HSV foliage-ratio inspection).
2. Transfer learning with **MobileNetV2** (~3.5M parameters) using built-in Keras data augmentation and an embedded `Rescaling(1/127.5, offset=-1.0)` layer so preprocessing matches identically at training and inference time.
3. Transparent confidence reporting showing all 6 class softmax probabilities alongside an automatic warning when top probability drops below 65%, top-2 margin is under 20%, or green foliage pixels are minimal.

---

### 7. Literature Survey
1. **Hughes, D. P., & Salathé, M. (2015).** *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv:1511.08060. Introduced the PlantVillage dataset of 50,000+ labeled leaf images.
2. **Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016).** *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science, 7:1419. Showed deep CNN transfer learning outperforms handcrafted color/texture features on PlantVillage imagery, while noting accuracy drops when testing on non-lab field photos.
3. **Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).** *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* IEEE/CVF CVPR. Established efficient depthwise-separable architectures suited for CPU and mobile deployment.

---

### 8. System Architecture
```
[User Browser / Web UI]
        │  Upload JPG / JPEG / PNG
        ▼
[Backend API (/api/predict)]
        │
        ▼
[Validation & Preprocessing (Pillow + OpenCV)]
   • Format check, EXIF transpose, blank check
   • Resize to 224×224 RGB, HSV foliage ratio
        │
        ▼
[Trained MobileNetV2 Keras Model (plant_model.keras)]
   • Rescaling [-1, 1] → MobileNetV2 backbone → GAP → Dense(128) → Softmax(6)
        │
        ▼
[Post-Processing & Agronomy Knowledge Base]
   • Top prediction, confidence %, top-2 margin
   • Out-of-scope warning check + Treatment/Prevention lookup
        │
        ▼
[Web Response: Result Card, Probability Bars, Session History]
```

---

### 9. Methodology
1. **Data Collection:** `download_dataset.py` retrieves 150 images per class across 6 classes via the official PlantVillage GitHub repository and verifies every file with Pillow.
2. **Data Splitting:** Deterministic random shuffle (`seed=42`) splits each class into 120 training images (80%) and 30 validation images (20%).
3. **Model Construction:** ImageNet-pretrained `MobileNetV2(include_top=False)` feeds into `GlobalAveragePooling2D`, `Dropout(0.3)`, `Dense(128, relu)`, `Dropout(0.2)`, and `Dense(6, softmax)`.
4. **Two-Phase Training:**
   - Phase 1 (Epochs 1–6): Base frozen, Adam (`lr = 1e-3`).
   - Phase 2 (Epochs 7–10): Top 20 convolutional layers unfrozen (with BatchNormalization kept frozen), Adam (`lr = 1e-4`), `EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)`.
5. **Evaluation:** Validation loss, accuracy, precision/recall/F1, and a 6×6 confusion matrix are computed via `scikit-learn` and persisted to `evaluation_results.json`.

---

### 10. Hardware and Software Requirements
**Hardware Requirements:**
- CPU: Dual-core x86_64 or ARM64 processor (AVX2 recommended)
- RAM: Minimum 4 GB (8 GB recommended for training larger subsets)
- Storage: 2 GB free disk space (for TensorFlow CPU, dataset subset, and saved model)

**Software Requirements:**
- Operating System: Linux, macOS, or Windows 10/11
- Python: Version 3.11
- Libraries: `tensorflow-cpu==2.18.0`, `pillow`, `opencv-python-headless`, `numpy`, `scikit-learn`, `flask`, `gunicorn`

---

### 11. Dataset Description
- **Source:** `https://github.com/spMohanty/PlantVillage-Dataset` (`raw/color`)
- **Subset Size:** 900 images total (720 training, 180 validation)
- **Classes (150 each):**
  - `Apple___Apple_scab` (Venturia inaequalis)
  - `Apple___healthy`
  - `Potato___Late_blight` (Phytophthora infestans)
  - `Potato___healthy`
  - `Tomato___Early_blight` (Alternaria solani)
  - `Tomato___healthy`
- **Limitations:** PlantVillage images depict detached single leaves placed on uniform studio backgrounds. Real-world field images with multiple overlapping leaves, harsh shadows, mud, or soil backgrounds differ from training conditions and may lower confidence.

---

### 12. Model Training Explanation
Deep learning from scratch on 720 images would overfit severely. **Transfer learning** reuses general edge, vein, and texture filters learned by MobileNetV2 on 1.4 million ImageNet photographs. During Phase 1, only the newly added dense classification layers adapt to plant leaf lesions. During Phase 2, gently unfreezing the top 20 convolutional layers at a 10× lower learning rate (`1e-4`) lets high-level feature maps specialize for fungal blotches and leaf margins without destroying lower-level filters. Data augmentation (flips, rotations, zoom, contrast) simulates varying leaf orientations.

---

### 13. Results and Evaluation
Measured on the 180 unseen validation images (30 per class):
- **Validation Accuracy:** **98.89%** (178 / 180 correct)
- **Validation Loss:** **0.0630**
- **Per-Class Performance:**
  - `Apple___Apple_scab`: Precision 1.00, Recall 1.00, F1 1.00 (30/30)
  - `Apple___healthy`: Precision 0.968, Recall 1.00, F1 0.984 (30/30)
  - `Potato___Late_blight`: Precision 1.00, Recall 0.933, F1 0.966 (28/30; 1 misclassified as Apple Healthy, 1 as Potato Healthy)
  - `Potato___healthy`: Precision 0.968, Recall 1.00, F1 0.984 (30/30)
  - `Tomato___Early_blight`: Precision 1.00, Recall 1.00, F1 1.00 (30/30)
  - `Tomato___healthy`: Precision 1.00, Recall 1.00, F1 1.00 (30/30)

---

### 14. Advantages and Limitations
**Advantages:**
- Fast CPU inference (<100 ms per image once loaded) and small model file.
- Genuine validation checks reject corrupt files and warn on low-confidence out-of-scope inputs.
- Beginner-friendly modular code separated into dataset download, training, prediction, and web server.

**Limitations:**
- Supports 6 specific crop/disease classes rather than all plant species.
- Trained on controlled PlantVillage backgrounds rather than unconstrained outdoor field imagery.
- Softmax confidence measures relative probability among the 6 known classes, not clinical certainty.

---

### 15. Future Enhancements
1. Scale training to all 38 PlantVillage classes plus field-collected datasets (such as PlantDoc).
2. Add Grad-CAM visual saliency heatmaps highlighting which leaf spots drove the prediction.
3. Convert the `.keras` model to TensorFlow Lite (`.tflite`) for offline Android/mobile field diagnosis.
4. Integrate multi-language agricultural extension advisories.

---

### 16. Conclusion
PlantGuard AI successfully implements an end-to-end plant leaf disease classification pipeline powered by a genuinely trained MobileNetV2 convolutional neural network. By combining real image validation, reproducible transfer learning, transparent confusion-matrix evaluation, and honest out-of-scope warnings, it serves as a reliable educational mini-project and practical decision-support baseline.

---

### 17. References
1. Hughes, D. P., & Salathé, M. (2015). *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv preprint arXiv:1511.08060.
2. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using deep learning for image-based plant disease detection.* Frontiers in Plant Science, 7, 1419.
3. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). *MobileNetV2: Inverted residuals and linear bottlenecks.* Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 4510–4520.
4. TensorFlow & Keras Documentation: `https://www.tensorflow.org/tutorials/images/transfer_learning`
5. PlantVillage Dataset Repository: `https://github.com/spMohanty/PlantVillage-Dataset`
