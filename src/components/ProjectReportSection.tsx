import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

type DocTab = 'academic' | 'architecture' | 'deployment';

export const ProjectReportSection: React.FC = () => {
  const [activeTab, setActiveTab] = useState<DocTab>('academic');
  const [copiedCmd, setCopiedCmd] = useState<string | null>(null);

  const copyCommand = (id: string, text: string) => {
    navigator.clipboard.writeText(text);
    setCopiedCmd(id);
    setTimeout(() => setCopiedCmd(null), 1800);
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-6 lg:p-8">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-200">
        <div>
          <h2 className="text-2xl font-semibold text-slate-900">
            Mini-Project Documentation &amp; Deployment Guide
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Complete engineering documentation, Python source structure, and free cloud deployment instructions.
          </p>
        </div>

        <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg self-start">
          <button
            type="button"
            onClick={() => setActiveTab('academic')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              activeTab === 'academic'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            College Report
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('architecture')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              activeTab === 'architecture'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Files &amp; Methodology
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('deployment')}
            className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
              activeTab === 'deployment'
                ? 'bg-white text-slate-900 shadow-xs'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Setup &amp; Deployment
          </button>
        </div>
      </div>

      {activeTab === 'academic' && (
        <div className="mt-6 grid grid-cols-1 md:grid-cols-2 gap-8 text-sm text-slate-700 leading-relaxed">
          <div className="space-y-5">
            <div>
              <h3 className="text-base font-semibold text-slate-900">1. Abstract &amp; Introduction</h3>
              <p className="mt-1.5">
                Plant diseases reduce global crop yields and threaten food security for smallholder farmers. Traditional manual inspection requires trained plant pathologists and is slow to scale across large fields. PlantGuard AI applies convolutional neural network transfer learning (MobileNetV2 pretrained on ImageNet) to classify leaf photographs across six PlantVillage categories covering Apple, Potato, and Tomato crops.
              </p>
            </div>

            <div>
              <h3 className="text-base font-semibold text-slate-900">2. Problem Statement &amp; Objectives</h3>
              <p className="mt-1.5">
                Early visual symptoms such as fungal lesions, concentric rings, and water-soaked blight spots are often misidentified without laboratory reference. Our objective is to deliver a reproducible, lightweight classification pipeline that validates uploaded JPG/PNG images, calculates genuine softmax class probabilities, warns users when confidence falls below safe thresholds, and pairs results with treatment and prevention guidance.
              </p>
            </div>

            <div>
              <h3 className="text-base font-semibold text-slate-900">3. Existing vs. Proposed System</h3>
              <p className="mt-1.5">
                Existing manual scouting is subjective and delayed, while heavyweight deep learning models require GPU servers unsuitable for low-cost student deployment. The proposed MobileNetV2 architecture uses depthwise separable convolutions (~3.5M parameters), enabling rapid CPU inference, automated Pillow/OpenCV validation, and transparent out-of-scope warnings.
              </p>
            </div>

            <div>
              <h3 className="text-base font-semibold text-slate-900">4. Literature Survey</h3>
              <p className="mt-1.5">
                Hughes &amp; Salathé (2015) introduced the open PlantVillage repository containing over 50,000 curated leaf photographs. Mohanty et al. (2016) demonstrated that deep convolutional networks achieve high classification accuracy on controlled PlantVillage imagery, while Sandler et al. (2018) established MobileNetV2 inverted residuals for resource-constrained visual recognition.
              </p>
            </div>
          </div>

          <div className="space-y-5">
            <div>
              <h3 className="text-base font-semibold text-slate-900">5. Dataset Description &amp; Limitations</h3>
              <p className="mt-1.5">
                We curated a balanced 900-image subset from <code className="text-xs bg-slate-100 px-1.5 py-0.5 rounded">spMohanty/PlantVillage-Dataset</code> (150 images per class across 6 classes, split 720 training / 180 validation). Limitation: PlantVillage images are captured against uniform lab backgrounds; field photos with complex soil backgrounds, extreme shadows, or unsupported crops may yield lower confidence and trigger our out-of-scope warning.
              </p>
            </div>

            <div>
              <h3 className="text-base font-semibold text-slate-900">6. Model Training &amp; Results</h3>
              <p className="mt-1.5">
                Training followed a two-stage transfer learning schedule: 6 epochs with the ImageNet MobileNetV2 backbone frozen (Adam lr = 1e-3), followed by 4 epochs fine-tuning the top 20 layers with BatchNormalization frozen (lr = 1e-4) and data augmentation (random flips, rotation, zoom, contrast). Evaluated on 180 held-out validation images, the model achieved <strong>98.89% validation accuracy</strong> (loss 0.0630).
              </p>
            </div>

            <div>
              <h3 className="text-base font-semibold text-slate-900">7. Advantages, Limitations &amp; Future Work</h3>
              <p className="mt-1.5">
                Advantages include fast CPU execution, small model footprint, and zero fabricated predictions. Limitations include restricted coverage (6 classes) and lab-background bias. Future enhancements include expanding to all 38 PlantVillage classes, adding field-collected datasets (PlantDoc), Grad-CAM lesion heatmaps, and TFLite mobile export.
              </p>
            </div>

            <div>
              <h3 className="text-base font-semibold text-slate-900">8. Conclusion &amp; References</h3>
              <p className="mt-1.5">
                PlantGuard AI proves that transfer learning provides an accurate, deployable decision-support baseline for beginner AI/ML projects, provided confidence scores are paired with domain warnings and expert agronomic confirmation. References: Hughes &amp; Salathé (arXiv:1511.08060); Mohanty et al. (Frontiers in Plant Science, 2016); Sandler et al. (CVPR, 2018).
              </p>
            </div>
          </div>
        </div>
      )}

      {activeTab === 'architecture' && (
        <div className="mt-6 grid grid-cols-1 lg:grid-cols-12 gap-8 text-sm text-slate-700">
          <div className="lg:col-span-5 space-y-3">
            <h3 className="text-base font-semibold text-slate-900">PlantGuardAI Folder Structure</h3>
            <pre className="bg-slate-900 text-slate-100 p-4 rounded-lg text-xs overflow-x-auto leading-relaxed">
{`PlantGuardAI/
├── app.py                 # Standalone Flask server
├── train.py               # MobileNetV2 training script
├── predict.py             # Pillow + OpenCV + Keras inference
├── download_dataset.py    # PlantVillage subset downloader
├── disease_knowledge.json # Treatment & prevention catalog
├── requirements.txt       # Python 3.11 dependencies
├── README.md              # Setup & college report
├── PROJECT_DOCUMENTATION.md
├── model/
│   ├── plant_model.keras
│   ├── class_names.json
│   ├── training_history.json
│   └── evaluation_results.json
├── dataset/
│   ├── train/ (720 images)
│   └── val/   (180 images)
├── templates/index.html
└── static/{style.css,script.js}`}
            </pre>
          </div>

          <div className="lg:col-span-7 space-y-4">
            <h3 className="text-base font-semibold text-slate-900">
              Hardware, Software &amp; Purpose of Each File
            </h3>
            <ul className="space-y-2.5">
              <li>
                <strong className="text-slate-900">download_dataset.py:</strong> Downloads and Pillow-verifies 900 real RGB images across 6 classes from the official PlantVillage GitHub repository and builds an 80/20 train/validation split.
              </li>
              <li>
                <strong className="text-slate-900">train.py:</strong> Applies data augmentation, trains MobileNetV2 (224×224 input, [-1, 1] rescaling layer), fine-tunes the top 20 layers, computes the validation confusion matrix, and saves <code className="text-xs bg-slate-100 px-1 rounded">plant_model.keras</code>.
              </li>
              <li>
                <strong className="text-slate-900">predict.py:</strong> Validates uploaded JPG/JPEG/PNG bytes with Pillow and OpenCV (format, dimensions, blank-frame check, HSV foliage ratio), executes <code className="text-xs bg-slate-100 px-1 rounded">model.predict()</code>, and flags out-of-scope confidence warnings.
              </li>
              <li>
                <strong className="text-slate-900">app.py:</strong> Loads the saved model once at startup and exposes <code className="text-xs bg-slate-100 px-1 rounded">/api/predict</code> and <code className="text-xs bg-slate-100 px-1 rounded">/api/model-info</code> for standalone Python deployment.
              </li>
              <li>
                <strong className="text-slate-900">Requirements:</strong> Python 3.11, TensorFlow 2.18 CPU, Pillow, OpenCV headless, scikit-learn, Flask, and 4 GB+ RAM (no GPU required for inference or small-subset training).
              </li>
            </ul>
          </div>
        </div>
      )}

      {activeTab === 'deployment' && (
        <div className="mt-6 space-y-6 text-sm text-slate-700">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="border border-slate-200 rounded-lg p-5">
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-base font-semibold text-slate-900">Local Python 3.11 Setup</h3>
                <button
                  type="button"
                  onClick={() =>
                    copyCommand(
                      'local',
                      'cd PlantGuardAI\npython3.11 -m venv venv && source venv/bin/activate\npip install -r requirements.txt\npython download_dataset.py\npython train.py\npython app.py'
                    )
                  }
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-teal-700 hover:text-teal-800"
                >
                  {copiedCmd === 'local' ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedCmd === 'local' ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="bg-slate-900 text-slate-100 p-3.5 rounded text-xs overflow-x-auto leading-relaxed">
{`cd PlantGuardAI
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python download_dataset.py
python train.py
python app.py`}
              </pre>
            </div>

            <div className="border border-slate-200 rounded-lg p-5">
              <div className="flex items-center justify-between mb-2">
                <h3 className="text-base font-semibold text-slate-900">
                  Hugging Face Spaces (Docker SDK, Python 3.11)
                </h3>
                <button
                  type="button"
                  onClick={() =>
                    copyCommand(
                      'hf',
                      'FROM python:3.11-slim\nWORKDIR /app\nCOPY requirements.txt .\nRUN pip install --no-cache-dir -r requirements.txt\nCOPY . .\nEXPOSE 7860\nCMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--timeout", "120", "app:app"]'
                    )
                  }
                  className="inline-flex items-center gap-1.5 text-xs font-medium text-teal-700 hover:text-teal-800"
                >
                  {copiedCmd === 'hf' ? <Check className="w-3.5 h-3.5" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedCmd === 'hf' ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="bg-slate-900 text-slate-100 p-3.5 rounded text-xs overflow-x-auto leading-relaxed">
{`FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 7860
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--timeout", "120", "app:app"]`}
              </pre>
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg p-5">
            <h4 className="text-sm font-semibold text-slate-900">
              Platform Compatibility Note (TensorFlow &amp; Python 3.11)
            </h4>
            <p className="mt-1 text-slate-600">
              TensorFlow 2.18 CPU requires Python 3.9–3.12 (Python 3.11 recommended) and approximately 600–900 MB of disk/RAM at runtime. Free serverless hosts with 250 MB bundle limits (such as Vercel Python functions) cannot package TensorFlow; deploy the <code className="text-xs bg-white px-1 py-0.5 border border-slate-200 rounded">PlantGuardAI/</code> folder on Hugging Face Spaces (16 GB free RAM, Docker SDK on port 7860) or Streamlit Community Cloud (choose Python 3.11 in Advanced Settings and commit <code className="text-xs bg-white px-1 py-0.5 border border-slate-200 rounded">model/plant_model.keras</code> + <code className="text-xs bg-white px-1 py-0.5 border border-slate-200 rounded">model/class_names.json</code>).
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
