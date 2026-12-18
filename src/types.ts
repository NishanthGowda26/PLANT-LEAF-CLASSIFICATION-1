export interface ClassProbability {
  class_id: string;
  plant_name: string;
  disease_name: string;
  status: 'Healthy' | 'Diseased' | string;
  probability: number;
  confidence_percent: number;
}

export interface PredictionResult {
  filename: string;
  predicted_class: string;
  plant_name: string;
  disease_name: string;
  status: 'Healthy' | 'Diseased' | string;
  pathogen: string;
  confidence: number;
  confidence_percent: number;
  confidence_margin_percent: number;
  out_of_scope_warning: boolean;
  warnings: string[];
  description: string;
  treatment: string[];
  prevention: string[];
  all_probabilities: ClassProbability[];
  image_metadata: {
    original_width: number;
    original_height: number;
    format: string;
    foliage_pixel_ratio: number;
  };
  disclaimer: string;
}

export interface SessionHistoryEntry {
  id: string;
  timestamp: string;
  previewUrl: string;
  result: PredictionResult;
}

export interface ValidationSample {
  classId: string;
  filename: string;
  plantName: string;
  diseaseName: string;
  status: string;
  url: string;
}

export interface ClassificationClassMetrics {
  precision: number;
  recall: number;
  'f1-score': number;
  support: number;
}

export interface EvaluationData {
  model_architecture: string;
  input_size: number[];
  dataset_source: string;
  num_classes: number;
  class_names: string[];
  train_samples: number;
  val_samples: number;
  val_loss: number;
  val_accuracy: number;
  confusion_matrix: number[][];
  classification_report: Record<string, ClassificationClassMetrics>;
  trained_at_utc: string;
}

export interface TrainingHistory {
  accuracy: number[];
  loss: number[];
  val_accuracy: number[];
  val_loss: number[];
}

export interface DiseaseKnowledgeEntry {
  plant_name: string;
  disease_name: string;
  status: string;
  pathogen: string;
  description: string;
  treatment: string[];
  prevention: string[];
}

export interface ModelInfoResponse {
  evaluation: EvaluationData | null;
  trainingHistory: TrainingHistory | null;
  knowledge: Record<string, DiseaseKnowledgeEntry> | null;
  datasetSummary: {
    source: string;
    images_per_class: number;
    train_ratio: number;
    classes: Record<string, { train: number; val: number; downloaded: number }>;
  } | null;
}
