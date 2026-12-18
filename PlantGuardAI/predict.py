"""
PlantGuard AI — Reusable Inference & Image Validation Module
Loads the trained MobileNetV2 Keras model and class labels once, validates
uploaded images using Pillow and OpenCV, preprocesses to 224x224 RGB,
runs genuine model inference, and returns structured diagnostic metadata.
"""

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "plant_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "model" / "class_names.json"
KNOWLEDGE_PATH = BASE_DIR / "disease_knowledge.json"
EVAL_PATH = BASE_DIR / "model" / "evaluation_results.json"

IMG_SIZE = (224, 224)
ALLOWED_FORMATS = {"JPEG", "JPG", "PNG"}
LOW_CONFIDENCE_THRESHOLD = 0.65
LOW_MARGIN_THRESHOLD = 0.20


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails format, integrity, or size validation."""


class LeafClassifier:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        class_names_path: Path = CLASS_NAMES_PATH,
        knowledge_path: Path = KNOWLEDGE_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run train.py first."
            )
        if not class_names_path.exists():
            raise FileNotFoundError(
                f"Class names file not found at {class_names_path}. Run train.py first."
            )

        self.model = keras.models.load_model(model_path, compile=False)
        self.class_names: list[str] = json.loads(
            class_names_path.read_text(encoding="utf-8")
        )
        self.knowledge: dict[str, Any] = json.loads(
            knowledge_path.read_text(encoding="utf-8")
        )

    def _validate_and_load_rgb(self, image_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
        if not image_bytes or len(image_bytes) < 64:
            raise ImageValidationError("Uploaded file is empty or too small to be a valid image.")
        if len(image_bytes) > 15 * 1024 * 1024:
            raise ImageValidationError("Image exceeds the 15 MB upload limit.")

        try:
            with Image.open(io.BytesIO(image_bytes)) as img_check:
                detected_format = (img_check.format or "").upper()
                img_check.verify()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ImageValidationError(
                "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG leaf photo."
            ) from exc

        if detected_format not in ALLOWED_FORMATS:
            raise ImageValidationError(
                f"Unsupported image format '{detected_format}'. Only JPG, JPEG, and PNG images are accepted."
            )

        with Image.open(io.BytesIO(image_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            width, height = img.size
            if width < 32 or height < 32:
                raise ImageValidationError(
                    f"Image resolution ({width}x{height}) is too small. Please upload an image at least 32x32 pixels."
                )
            rgb_img = img.convert("RGB")
            rgb_array = np.asarray(rgb_img, dtype=np.uint8)

        # OpenCV preprocessing & basic leaf color distribution check (HSV)
        resized_bgr = cv2.resize(
            cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR),
            IMG_SIZE,
            interpolation=cv2.INTER_AREA,
        )
        hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)
        # Broad botanical hue range (yellow-green to deep green/olive/brownish-green foliage)
        foliage_mask = cv2.inRange(hsv, (20, 25, 25), (95, 255, 255))
        foliage_ratio = float(np.count_nonzero(foliage_mask)) / float(IMG_SIZE[0] * IMG_SIZE[1])

        # Also check image sharpness / blank frame (std dev of grayscale)
        gray = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
        pixel_std = float(np.std(gray))
        if pixel_std < 3.0:
            raise ImageValidationError(
                "The uploaded image appears blank or uniform. Please upload a clear photograph of a plant leaf."
            )

        resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        meta = {
            "original_width": int(width),
            "original_height": int(height),
            "format": detected_format,
            "foliage_pixel_ratio": round(foliage_ratio, 4),
        }
        return resized_rgb, meta

    def predict_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        preprocessed_rgb, image_meta = self._validate_and_load_rgb(image_bytes)
        batch = np.expand_dims(preprocessed_rgb, axis=0)

        probs = self.model.predict(batch, verbose=0)[0]
        probs = np.asarray(probs, dtype=np.float64)

        sorted_indices = np.argsort(probs)[::-1]
        top_idx = int(sorted_indices[0])
        second_idx = int(sorted_indices[1]) if len(sorted_indices) > 1 else top_idx

        top_class = self.class_names[top_idx]
        top_prob = float(probs[top_idx])
        second_prob = float(probs[second_idx]) if len(sorted_indices) > 1 else 0.0
        margin = top_prob - second_prob

        info = self.knowledge.get(top_class, {})
        all_predictions = []
        for idx in sorted_indices:
            cls_name = self.class_names[int(idx)]
            cls_info = self.knowledge.get(cls_name, {})
            all_predictions.append(
                {
                    "class_id": cls_name,
                    "plant_name": cls_info.get("plant_name", cls_name),
                    "disease_name": cls_info.get("disease_name", cls_name),
                    "status": cls_info.get("status", "Unknown"),
                    "probability": round(float(probs[int(idx)]), 6),
                    "confidence_percent": round(float(probs[int(idx)]) * 100.0, 2),
                }
            )

        warnings: list[str] = []
        out_of_scope = False

        if top_prob < LOW_CONFIDENCE_THRESHOLD:
            out_of_scope = True
            warnings.append(
                f"Low model confidence ({top_prob * 100:.1f}%). This image may belong to a plant species, disease, lighting condition, or non-leaf subject outside the 6 trained PlantVillage categories."
            )
        elif margin < LOW_MARGIN_THRESHOLD:
            warnings.append(
                f"Narrow margin ({margin * 100:.1f}%) between top two candidate classes. Visual symptoms may overlap; consider uploading a clearer single-leaf photo."
            )

        if image_meta["foliage_pixel_ratio"] < 0.06:
            out_of_scope = True
            warnings.append(
                "Very little green/foliage coloration was detected in this image. Ensure the photo clearly frames a plant leaf against a plain background."
            )

        return {
            "predicted_class": top_class,
            "plant_name": info.get("plant_name", top_class),
            "disease_name": info.get("disease_name", top_class),
            "status": info.get("status", "Unknown"),
            "pathogen": info.get("pathogen", "N/A"),
            "confidence": round(top_prob, 6),
            "confidence_percent": round(top_prob * 100.0, 2),
            "confidence_margin_percent": round(margin * 100.0, 2),
            "out_of_scope_warning": out_of_scope,
            "warnings": warnings,
            "description": info.get("description", ""),
            "treatment": info.get("treatment", []),
            "prevention": info.get("prevention", []),
            "all_probabilities": all_predictions,
            "image_metadata": image_meta,
            "disclaimer": (
                "Model confidence reflects the softmax probability across the 6 supported PlantVillage classes—it is not a guaranteed clinical diagnostic accuracy. "
                "Consult an agricultural extension officer or plant pathologist before applying chemical treatments."
            ),
        }

    def predict_file(self, file_path: str | Path) -> dict[str, Any]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        return self.predict_bytes(path.read_bytes())


def run_stdio_worker() -> None:
    classifier = LeafClassifier()
    # Signal readiness to parent Node process
    sys.stdout.write(json.dumps({"ready": True, "classes": classifier.class_names}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            payload = json.loads(line)
            req_id = payload.get("id")
            if payload.get("cmd") == "ping":
                resp = {"id": req_id, "ok": True, "pong": True}
            elif "image_base64" in payload:
                raw_b64 = payload["image_base64"]
                if "," in raw_b64 and raw_b64.startswith("data:"):
                    raw_b64 = raw_b64.split(",", 1)[1]
                image_bytes = base64.b64decode(raw_b64)
                result = classifier.predict_bytes(image_bytes)
                resp = {"id": req_id, "ok": True, "result": result}
            elif "file_path" in payload:
                result = classifier.predict_file(payload["file_path"])
                resp = {"id": req_id, "ok": True, "result": result}
            else:
                resp = {"id": req_id, "ok": False, "error": "Missing image_base64 or file_path"}
        except ImageValidationError as exc:
            resp = {"id": req_id, "ok": False, "validation_error": True, "error": str(exc)}
        except Exception as exc:
            resp = {"id": req_id, "ok": False, "error": str(exc)}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description="PlantGuard AI Leaf Disease Predictor")
    parser.add_argument("image", nargs="?", help="Path to a leaf image (JPG, JPEG, PNG)")
    parser.add_argument(
        "--stdio-worker",
        action="store_true",
        help="Run persistent JSON-lines inference worker over stdin/stdout",
    )
    args = parser.parse_args()

    if args.stdio_worker:
        run_stdio_worker()
        return

    if not args.image:
        parser.error("Provide an image path or --stdio-worker")

    classifier = LeafClassifier()
    result = classifier.predict_file(args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
