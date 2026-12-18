import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  FileImage,
  Loader2,
  RotateCcw,
  ShieldAlert,
  Upload,
} from 'lucide-react';
import { EvaluationCharts } from './components/EvaluationCharts';
import { ProjectReportSection } from './components/ProjectReportSection';
import type {
  ModelInfoResponse,
  PredictionResult,
  SessionHistoryEntry,
  ValidationSample,
} from './types';

const HERO_IMAGE_PATH = '/src/assets/images/botanical_leaf_lab_1797569907998.jpg';

const ALLOWED_EXTENSIONS = ['jpg', 'jpeg', 'png'];
const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png'];
const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024;

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('Failed to read selected image file.'));
    reader.readAsDataURL(file);
  });
}

export default function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const analyzerRef = useRef<HTMLElement | null>(null);

  const [heroImgFailed, setHeroImgFailed] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const [isPredicting, setIsPredicting] = useState(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [resultPreviewUrl, setResultPreviewUrl] = useState<string | null>(null);

  const [history, setHistory] = useState<SessionHistoryEntry[]>([]);
  const [samples, setSamples] = useState<ValidationSample[]>([]);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);

  useEffect(() => {
    fetch('/api/model-info')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setModelInfo(data);
      })
      .catch(() => {});

    fetch('/api/samples')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data?.samples) setSamples(data.samples);
      })
      .catch(() => {});
  }, []);

  const validateAndLoadFile = async (file: File | undefined | null) => {
    setErrorMessage(null);
    if (!file) return;

    const ext = file.name.split('.').pop()?.toLowerCase() || '';
    if (!ALLOWED_MIME_TYPES.includes(file.type) && !ALLOWED_EXTENSIONS.includes(ext)) {
      setErrorMessage(
        `Unsupported format "${file.name}". Please upload a valid JPG, JPEG, or PNG leaf image.`
      );
      return;
    }
    if (file.size > MAX_FILE_SIZE_BYTES) {
      setErrorMessage('Image file exceeds the 15 MB limit. Please select a smaller photograph.');
      return;
    }

    try {
      const dataUrl = await readFileAsDataUrl(file);
      setSelectedFile(file);
      setPreviewUrl(dataUrl);
    } catch (err: any) {
      setErrorMessage(err?.message || 'Could not read image file.');
    }
  };

  const handleLoadValidationSample = async (sample: ValidationSample) => {
    setErrorMessage(null);
    setLoadingSampleId(sample.classId);
    try {
      const response = await fetch(sample.url);
      if (!response.ok) throw new Error('Unable to load validation leaf specimen.');
      const blob = await response.blob();
      const file = new File([blob], sample.filename, { type: blob.type || 'image/jpeg' });
      const dataUrl = await readFileAsDataUrl(file);
      setSelectedFile(file);
      setPreviewUrl(dataUrl);
    } catch (err: any) {
      setErrorMessage(err?.message || 'Failed to load validation specimen.');
    } finally {
      setLoadingSampleId(null);
    }
  };

  const handleAnalyze = async () => {
    if (!selectedFile || !previewUrl) return;
    setErrorMessage(null);
    setIsPredicting(true);

    try {
      const response = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          imageBase64: previewUrl,
          filename: selectedFile.name,
        }),
      });

      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || 'Classification failed.');
      }

      const result = data as PredictionResult;
      setPrediction(result);
      setResultPreviewUrl(previewUrl);

      const newEntry: SessionHistoryEntry = {
        id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        timestamp: new Date().toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        }),
        previewUrl,
        result,
      };
      setHistory((prev) => [newEntry, ...prev]);
    } catch (err: any) {
      setErrorMessage(err?.message || 'Prediction request failed.');
    } finally {
      setIsPredicting(false);
    }
  };

  const handleResetUpload = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setErrorMessage(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const triggerHeroUpload = () => {
    analyzerRef.current?.scrollIntoView({ behavior: 'smooth' });
    setTimeout(() => {
      fileInputRef.current?.click();
    }, 250);
  };

  const evaluation = modelInfo?.evaluation;
  const trainingHistory = modelInfo?.trainingHistory;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Bar Contract: 3 zones, single line, zero pills */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-xs border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            PlantGuard AI
          </a>

          <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
            <a
              href="#analyzer"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Analyzer
            </a>
            <a
              href="#workflow"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              How It Works
            </a>
            <a
              href="#evaluation"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Model Evaluation
            </a>
            <a
              href="#report"
              className="hover:text-slate-900 hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0"
            >
              Project Report
            </a>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={triggerHeroUpload}
              className="px-4 py-2 text-xs sm:text-sm font-semibold text-white bg-teal-700 hover:bg-teal-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Upload Leaf Image
            </button>
          </div>
        </div>
      </header>

      <main id="top" className="flex-1">
        {/* Hero Section */}
        <section className="bg-white border-b border-slate-200">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 py-12 lg:py-16">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-stretch">
              <div className="lg:col-span-7 flex flex-col justify-center">
                <p className="text-xs font-medium text-slate-500">
                  MobileNetV2 Transfer Learning · PlantVillage Subset · Python &amp; TensorFlow
                </p>
                <h1 className="mt-3 text-3xl sm:text-4xl lg:text-5xl font-bold tracking-tight text-slate-900 text-balance leading-[1.12]">
                  Plant Leaf Disease Classification System
                </h1>
                <p className="mt-4 text-base text-slate-600 max-w-[65ch] leading-relaxed">
                  Upload a photograph of an Apple, Potato, or Tomato leaf to run genuine neural-network classification. PlantGuard AI validates image integrity, detects healthy versus diseased foliage, computes real softmax confidence percentages, and delivers actionable treatment guidance.
                </p>

                <div className="mt-7 flex flex-wrap items-center gap-4">
                  <button
                    type="button"
                    onClick={triggerHeroUpload}
                    className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-teal-700 hover:bg-teal-800 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                  >
                    <Upload className="w-4 h-4" />
                    Upload Leaf Image
                  </button>
                  <a
                    href="#evaluation"
                    className="px-5 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-300 hover:border-slate-400 hover:text-slate-900 rounded-md transition-colors whitespace-nowrap shrink-0"
                  >
                    View Evaluation Metrics
                  </a>
                </div>

                <div className="mt-8 pt-6 border-t border-slate-200 flex flex-wrap items-center gap-x-6 gap-y-2 text-xs font-mono tabular-nums text-slate-500">
                  <span>
                    Validation Accuracy:{' '}
                    <strong className="text-slate-900">
                      {evaluation ? `${(evaluation.val_accuracy * 100).toFixed(2)}%` : '98.89%'}
                    </strong>
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>
                    Trained Classes:{' '}
                    <strong className="text-slate-900">
                      {evaluation ? evaluation.num_classes : 6}
                    </strong>
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>
                    Input Tensor: <strong className="text-slate-900">224×224 RGB</strong>
                  </span>
                </div>
              </div>

              <div className="lg:col-span-5">
                <div className="h-full min-h-[260px] bg-slate-100 border border-slate-200 rounded-lg overflow-hidden flex flex-col">
                  {!heroImgFailed ? (
                    <img
                      src={HERO_IMAGE_PATH}
                      alt="Healthy tomato leaf specimen on laboratory inspection surface with metric scale"
                      referrerPolicy="no-referrer"
                      onError={() => setHeroImgFailed(true)}
                      className="w-full h-64 lg:h-full object-cover"
                    />
                  ) : (
                    <div className="flex-1 flex flex-col items-center justify-center p-8 text-center bg-gradient-to-br from-slate-100 to-teal-50">
                      <FileImage className="w-10 h-10 text-teal-700 mb-3" />
                      <p className="text-sm font-medium text-slate-700">
                        Botanical Specimen Inspection Stage
                      </p>
                      <p className="text-xs text-slate-500 mt-1">224×224 RGB Preprocessing Pipeline</p>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Main Analyzer Workspace */}
        <section id="analyzer" ref={analyzerRef} className="max-w-7xl mx-auto px-4 sm:px-6 py-12">
          <div className="mb-8">
            <h2 className="text-2xl font-semibold text-slate-900">Leaf Diagnostic Analyzer</h2>
            <p className="mt-1 text-sm text-slate-600">
              All predictions are computed live by the trained MobileNetV2 Keras model (<code className="text-xs bg-slate-200/70 px-1.5 py-0.5 rounded">plant_model.keras</code>).
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Column: Upload & Specimen Picker */}
            <div className="lg:col-span-5 space-y-6">
              <div className="bg-white border border-slate-200 rounded-lg p-6">
                <h3 className="text-base font-semibold text-slate-900 mb-4">
                  1. Upload Leaf Photograph
                </h3>

                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                  onChange={(e) => validateAndLoadFile(e.target.files?.[0])}
                  className="hidden"
                />

                {!previewUrl ? (
                  <div
                    role="button"
                    tabIndex={0}
                    onClick={() => fileInputRef.current?.click()}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        fileInputRef.current?.click();
                      }
                    }}
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      validateAndLoadFile(e.dataTransfer.files?.[0]);
                    }}
                    className={`border-2 border-dashed rounded-lg p-8 text-center transition-colors cursor-pointer ${
                      isDragging
                        ? 'border-teal-700 bg-teal-50/50'
                        : 'border-slate-300 bg-slate-50 hover:border-slate-400'
                    }`}
                  >
                    <Upload className="w-8 h-8 text-slate-400 mx-auto mb-3" />
                    <p className="text-sm font-medium text-slate-800">
                      Drop a leaf photo here or click to select
                    </p>
                    <p className="text-xs text-slate-500 mt-1">
                      Accepted formats: JPG, JPEG, PNG · Max 15 MB
                    </p>
                  </div>
                ) : (
                  <div className="space-y-4">
                    <div className="bg-slate-100 border border-slate-200 rounded-lg overflow-hidden">
                      <img
                        src={previewUrl}
                        alt="Uploaded leaf specimen preview"
                        className="w-full h-64 object-contain"
                      />
                    </div>
                    <div className="flex items-center justify-between gap-4 text-xs text-slate-600">
                      <span className="truncate font-mono">{selectedFile?.name}</span>
                      <button
                        type="button"
                        onClick={handleResetUpload}
                        className="inline-flex items-center gap-1.5 font-medium text-teal-700 hover:text-teal-800 whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        Upload Another Image
                      </button>
                    </div>
                  </div>
                )}

                {errorMessage && (
                  <div
                    role="alert"
                    className="mt-4 p-3.5 bg-rose-50 border border-rose-200 rounded-md text-xs text-rose-800 flex items-start gap-2.5"
                  >
                    <AlertTriangle className="w-4 h-4 text-rose-700 shrink-0 mt-0.5" />
                    <span>{errorMessage}</span>
                  </div>
                )}

                <div className="mt-5">
                  <button
                    type="button"
                    disabled={!selectedFile || isPredicting}
                    onClick={handleAnalyze}
                    className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-teal-700 hover:bg-teal-800 disabled:bg-slate-300 disabled:text-slate-500 disabled:cursor-not-allowed rounded-md transition-colors cursor-pointer"
                  >
                    {isPredicting ? (
                      <>
                        <Loader2 className="w-4 h-4 animate-spin" />
                        Running MobileNetV2 Inference...
                      </>
                    ) : (
                      'Analyze Leaf'
                    )}
                  </button>
                </div>
              </div>

              {/* Validation Specimens */}
              {samples.length > 0 && (
                <div className="bg-white border border-slate-200 rounded-lg p-6">
                  <div className="mb-3">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Test with Held-Out Validation Leaves
                    </h3>
                    <p className="text-xs text-slate-500 mt-0.5">
                      Load an unseen image from the PlantVillage validation split, then click Analyze Leaf.
                    </p>
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                    {samples.map((sample) => (
                      <button
                        key={sample.classId}
                        type="button"
                        onClick={() => handleLoadValidationSample(sample)}
                        disabled={loadingSampleId === sample.classId}
                        className="group text-left border border-slate-200 hover:border-teal-700 rounded-md p-2 transition-colors bg-slate-50/50 hover:bg-white cursor-pointer"
                      >
                        <div className="aspect-square w-full bg-slate-100 rounded overflow-hidden mb-1.5">
                          <img
                            src={sample.url}
                            alt={`${sample.plantName} ${sample.diseaseName}`}
                            className="w-full h-full object-cover"
                            referrerPolicy="no-referrer"
                          />
                        </div>
                        <p className="text-xs font-medium text-slate-900 truncate">
                          {sample.plantName.split(' (')[0]}
                        </p>
                        <p className="text-[11px] text-slate-500 truncate">
                          {sample.diseaseName}
                        </p>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {/* Right Column: Real Prediction Results */}
            <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-6 lg:p-8">
              {!prediction ? (
                <div className="py-16 text-center max-w-md mx-auto">
                  <FileImage className="w-10 h-10 text-slate-300 mx-auto mb-3" />
                  <h3 className="text-base font-semibold text-slate-900">
                    Awaiting Leaf Specimen
                  </h3>
                  <p className="mt-1.5 text-sm text-slate-500">
                    Upload a JPG, JPEG, or PNG leaf photograph on the left and select <strong>Analyze Leaf</strong> to view species identification, disease status, confidence score, and agronomic guidance.
                  </p>
                  <div className="mt-6 pt-5 border-t border-slate-100 text-xs text-slate-500">
                    Supported categories: Apple Scab, Apple Healthy, Potato Late Blight, Potato Healthy, Tomato Early Blight, Tomato Healthy.
                  </div>
                </div>
              ) : (
                <div className="space-y-6">
                  {/* Top Header */}
                  <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4 pb-5 border-b border-slate-200">
                    <div>
                      <div className="flex items-center gap-2 text-xs text-slate-500">
                        <span>{prediction.filename}</span>
                        <span aria-hidden="true">·</span>
                        <span className="font-mono tabular-nums">
                          {prediction.image_metadata.original_width}×
                          {prediction.image_metadata.original_height} {prediction.image_metadata.format}
                        </span>
                      </div>
                      <h3 className="mt-1.5 text-xl font-bold text-slate-900">
                        {prediction.plant_name}
                      </h3>
                      <p className="text-base font-medium text-slate-700 mt-0.5">
                        {prediction.disease_name}
                      </p>
                      <p className="text-xs text-slate-500 mt-1">
                        Pathogen: {prediction.pathogen}
                      </p>
                    </div>

                    <div className="sm:text-right shrink-0">
                      <p className="text-xs text-slate-500">Model Confidence</p>
                      <p className="text-3xl font-bold font-mono tabular-nums text-slate-900 mt-0.5">
                        {prediction.confidence_percent.toFixed(2)}%
                      </p>
                      <div className="mt-1 inline-flex items-center gap-1.5 text-xs font-semibold">
                        {prediction.status === 'Healthy' ? (
                          <span className="inline-flex items-center gap-1 text-emerald-700">
                            <CheckCircle2 className="w-4 h-4" />
                            Healthy Foliage
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-rose-700">
                            <AlertTriangle className="w-4 h-4" />
                            Diseased Foliage
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Out-of-scope or low-confidence warning */}
                  {prediction.warnings && prediction.warnings.length > 0 && (
                    <div
                      role="alert"
                      className="p-4 bg-amber-50 border border-amber-300 rounded-md text-xs text-amber-950 flex items-start gap-3"
                    >
                      <ShieldAlert className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
                      <div className="space-y-1">
                        <p className="font-semibold text-amber-900">
                          Out-of-Scope or Low-Confidence Notice
                        </p>
                        {prediction.warnings.map((w, idx) => (
                          <p key={idx} className="leading-relaxed">
                            {w}
                          </p>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Analyzed Image + Disease Overview */}
                  <div className="grid grid-cols-1 sm:grid-cols-12 gap-5 items-start">
                    {resultPreviewUrl && (
                      <div className="sm:col-span-4 bg-slate-100 border border-slate-200 rounded-md overflow-hidden">
                        <img
                          src={resultPreviewUrl}
                          alt={`Analyzed leaf: ${prediction.plant_name}`}
                          className="w-full h-36 object-cover"
                        />
                      </div>
                    )}
                    <div className={resultPreviewUrl ? 'sm:col-span-8' : 'sm:col-span-12'}>
                      <h4 className="text-sm font-semibold text-slate-900">
                        Pathology Overview
                      </h4>
                      <p className="mt-1.5 text-sm text-slate-600 leading-relaxed">
                        {prediction.description}
                      </p>
                    </div>
                  </div>

                  {/* Treatment & Prevention */}
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-2">
                    <div>
                      <h4 className="text-sm font-semibold text-slate-900 mb-2">
                        Recommended Treatment
                      </h4>
                      <ul className="space-y-1.5 text-sm text-slate-600 list-disc pl-4">
                        {prediction.treatment.map((step, i) => (
                          <li key={i}>{step}</li>
                        ))}
                      </ul>
                    </div>
                    <div>
                      <h4 className="text-sm font-semibold text-slate-900 mb-2">
                        Prevention Tips
                      </h4>
                      <ul className="space-y-1.5 text-sm text-slate-600 list-disc pl-4">
                        {prediction.prevention.map((tip, i) => (
                          <li key={i}>{tip}</li>
                        ))}
                      </ul>
                    </div>
                  </div>

                  {/* All 6 Class Probabilities */}
                  <div className="pt-4 border-t border-slate-200">
                    <div className="flex items-center justify-between mb-3">
                      <h4 className="text-sm font-semibold text-slate-900">
                        Softmax Probability Breakdown
                      </h4>
                      <span className="text-xs font-mono tabular-nums text-slate-500">
                        Top-2 Margin: {prediction.confidence_margin_percent.toFixed(2)}%
                      </span>
                    </div>
                    <div className="space-y-2.5">
                      {prediction.all_probabilities.map((item) => (
                        <div key={item.class_id}>
                          <div className="flex items-center justify-between text-xs mb-1">
                            <span className="font-medium text-slate-700">
                              {item.plant_name.split(' (')[0]} — {item.disease_name}
                            </span>
                            <span className="font-mono tabular-nums text-slate-900">
                              {item.confidence_percent.toFixed(2)}%
                            </span>
                          </div>
                          <div className="h-2 bg-slate-100 rounded-xs overflow-hidden">
                            <div
                              className={`h-full transition-all duration-200 ${
                                item.class_id === prediction.predicted_class
                                  ? 'bg-teal-700'
                                  : 'bg-slate-300'
                              }`}
                              style={{ width: `${Math.max(item.confidence_percent, 0.5)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Accuracy vs Confidence Disclaimer */}
                  <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md text-xs text-slate-600 leading-relaxed">
                    <strong className="text-slate-800">Diagnostic Caution:</strong>{' '}
                    {prediction.disclaimer}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Session History */}
          <div className="mt-8 bg-white border border-slate-200 rounded-lg p-6">
            <div className="flex items-center justify-between mb-4">
              <div>
                <h3 className="text-base font-semibold text-slate-900">
                  Session Prediction History
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  All leaf classifications executed during this session.
                </p>
              </div>
              {history.length > 0 && (
                <button
                  type="button"
                  onClick={() => setHistory([])}
                  className="text-xs font-medium text-slate-500 hover:text-slate-900 cursor-pointer"
                >
                  Clear Session History
                </button>
              )}
            </div>

            {history.length === 0 ? (
              <p className="text-sm text-slate-500 py-4">
                No leaf specimens analyzed yet in this session.
              </p>
            ) : (
              <div className="overflow-x-auto">
                <table className="w-full text-sm border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 text-xs text-slate-500 text-left">
                      <th className="py-2 pr-4 font-medium">Specimen</th>
                      <th className="py-2 pr-4 font-medium">Plant Species</th>
                      <th className="py-2 pr-4 font-medium">Classification</th>
                      <th className="py-2 pr-4 font-medium">Status</th>
                      <th className="py-2 pr-4 font-medium text-right">Confidence</th>
                      <th className="py-2 font-medium text-right">Time</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {history.map((entry) => (
                      <tr
                        key={entry.id}
                        onClick={() => {
                          setPrediction(entry.result);
                          setResultPreviewUrl(entry.previewUrl);
                        }}
                        className="hover:bg-slate-50 cursor-pointer transition-colors"
                      >
                        <td className="py-2.5 pr-4">
                          <div className="flex items-center gap-2.5">
                            <img
                              src={entry.previewUrl}
                              alt={entry.result.filename}
                              className="w-8 h-8 rounded object-cover border border-slate-200 shrink-0"
                            />
                            <span className="font-mono text-xs text-slate-700 truncate max-w-[160px]">
                              {entry.result.filename}
                            </span>
                          </div>
                        </td>
                        <td className="py-2.5 pr-4 text-slate-800">
                          {entry.result.plant_name.split(' (')[0]}
                        </td>
                        <td className="py-2.5 pr-4 font-medium text-slate-900">
                          {entry.result.disease_name}
                        </td>
                        <td className="py-2.5 pr-4">
                          <span
                            className={`text-xs font-semibold ${
                              entry.result.status === 'Healthy'
                                ? 'text-emerald-700'
                                : 'text-rose-700'
                            }`}
                          >
                            {entry.result.status}
                          </span>
                        </td>
                        <td className="py-2.5 pr-4 text-right font-mono tabular-nums text-slate-900">
                          {entry.result.confidence_percent.toFixed(2)}%
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-xs text-slate-500">
                          {entry.timestamp}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>

        {/* How It Works Section */}
        <section id="workflow" className="bg-white border-y border-slate-200">
          <div className="max-w-7xl mx-auto px-4 sm:px-6 py-12">
            <h2 className="text-2xl font-semibold text-slate-900">How It Works</h2>
            <p className="mt-1 text-sm text-slate-600 max-w-[65ch]">
              End-to-end computer vision pipeline executing from image validation through MobileNetV2 inference.
            </p>

            <div className="mt-8 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
              <div className="border border-slate-200 rounded-lg p-5 bg-slate-50/50">
                <p className="text-xs font-mono text-teal-700 font-semibold">01. Validation</p>
                <h3 className="mt-2 text-base font-semibold text-slate-900">
                  Image Format &amp; Integrity
                </h3>
                <p className="mt-1.5 text-sm text-slate-600">
                  Pillow verifies JPG, JPEG, or PNG headers, corrects EXIF orientation, and rejects blank or corrupted files.
                </p>
              </div>

              <div className="border border-slate-200 rounded-lg p-5 bg-slate-50/50">
                <p className="text-xs font-mono text-teal-700 font-semibold">02. Preprocessing</p>
                <h3 className="mt-2 text-base font-semibold text-slate-900">
                  224×224 RGB Normalization
                </h3>
                <p className="mt-1.5 text-sm text-slate-600">
                  OpenCV resizes the leaf frame to 224×224 RGB and measures foliage hue ratio before scaling pixels to [-1, 1].
                </p>
              </div>

              <div className="border border-slate-200 rounded-lg p-5 bg-slate-50/50">
                <p className="text-xs font-mono text-teal-700 font-semibold">03. Inference</p>
                <h3 className="mt-2 text-base font-semibold text-slate-900">
                  MobileNetV2 Classification
                </h3>
                <p className="mt-1.5 text-sm text-slate-600">
                  Fine-tuned convolutional layers compute softmax probabilities across the 6 supported PlantVillage classes.
                </p>
              </div>

              <div className="border border-slate-200 rounded-lg p-5 bg-slate-50/50">
                <p className="text-xs font-mono text-teal-700 font-semibold">04. Guidance</p>
                <h3 className="mt-2 text-base font-semibold text-slate-900">
                  Treatment &amp; Caution Flags
                </h3>
                <p className="mt-1.5 text-sm text-slate-600">
                  Displays confidence percentages, flags low-confidence out-of-scope inputs, and advises expert verification.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* Model Evaluation & Dataset Section */}
        <section id="evaluation" className="max-w-7xl mx-auto px-4 sm:px-6 py-12">
          <div className="mb-8">
            <h2 className="text-2xl font-semibold text-slate-900">
              Model Training &amp; Validation Evaluation
            </h2>
            <p className="mt-1 text-sm text-slate-600 max-w-[70ch]">
              Measured metrics from training <code className="text-xs bg-slate-200/70 px-1.5 py-0.5 rounded">train.py</code> on 900 real PlantVillage images (720 training, 180 held-out validation).
            </p>
          </div>

          {evaluation && trainingHistory ? (
            <EvaluationCharts evaluation={evaluation} history={trainingHistory} />
          ) : (
            <div className="bg-white border border-slate-200 rounded-lg p-8 text-sm text-slate-500">
              Loading real model evaluation metrics...
            </div>
          )}

          {/* Dataset Limitations */}
          <div className="mt-6 bg-white border border-slate-200 rounded-lg p-6">
            <h3 className="text-base font-semibold text-slate-900">
              Dataset Scope &amp; Model Limitations
            </h3>
            <div className="mt-2 grid grid-cols-1 md:grid-cols-2 gap-6 text-sm text-slate-600 leading-relaxed">
              <p>
                <strong className="text-slate-800">Dataset Source:</strong> Images were curated from the public <code className="text-xs bg-slate-100 px-1 py-0.5 rounded">spMohanty/PlantVillage-Dataset</code> repository (<code className="text-xs bg-slate-100 px-1 py-0.5 rounded">raw/color</code>), selecting 150 images per class across 6 categories (Apple Scab, Apple Healthy, Potato Late Blight, Potato Healthy, Tomato Early Blight, Tomato Healthy).
              </p>
              <p>
                <strong className="text-slate-800">Known Limitations:</strong> The model only recognizes those 6 categories and was trained on single leaves photographed under controlled lab lighting. Model confidence represents softmax probability over the 6 known classes rather than clinical certainty; always confirm with an agronomist before applying fungicides.
              </p>
            </div>
          </div>
        </section>

        {/* College Mini-Project Documentation & Deployment */}
        <section id="report" className="max-w-7xl mx-auto px-4 sm:px-6 pb-16">
          <ProjectReportSection />
        </section>
      </main>

      <footer className="bg-white border-t border-slate-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-6 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <p>PlantGuard AI · Plant Leaf Classification System</p>
          <p>MobileNetV2 Transfer Learning · PlantVillage Dataset · Educational Decision Support</p>
        </div>
      </footer>
    </div>
  );
}
