"""
PlantGuard AI — Model Training Script (MobileNetV2 Transfer Learning)
Trains an image classifier on the curated PlantVillage dataset subset,
evaluates validation accuracy and confusion matrix, and saves the
reusable Keras model, class labels, training history, and evaluation metrics.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
MODEL_DIR = BASE_DIR / "model"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 6
FINE_TUNE_EPOCHS = 4
SEED = 42


def build_datasets():
    if not TRAIN_DIR.exists() or not VAL_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folders not found at {DATASET_DIR}. Run download_dataset.py first."
        )

    train_ds = keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )
    val_ds = keras.utils.image_dataset_from_directory(
        VAL_DIR,
        label_mode="categorical",
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    class_names = list(train_ds.class_names)
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)
    return train_ds, val_ds, class_names


def build_model(num_classes: int):
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.12),
            layers.RandomContrast(0.1),
        ],
        name="leaf_augmentation",
    )

    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="leaf_image")
    x = data_augmentation(inputs)
    # Normalize [0, 255] -> [-1, 1] directly inside the saved graph (no Lambda layer)
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale")(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    x = layers.Dense(128, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="PlantGuard_MobileNetV2")
    return model, base_model


def main():
    keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_names = build_datasets()
    num_classes = len(class_names)
    print(f"Loaded {num_classes} classes: {class_names}")

    model, base_model = build_model(num_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\n--- Phase 1: Training classification head (MobileNetV2 base frozen) ---")
    history_phase1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=INITIAL_EPOCHS,
        verbose=1,
    )

    print("\n--- Phase 2: Fine-tuning top 20 layers of MobileNetV2 ---")
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    # Keep BatchNormalization layers frozen for transfer learning stability
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
    )

    total_epochs = INITIAL_EPOCHS + FINE_TUNE_EPOCHS
    history_phase2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=INITIAL_EPOCHS,
        callbacks=[early_stop],
        verbose=1,
    )

    # Combine training history
    combined_history = {}
    for key in history_phase1.history:
        combined_history[key] = [
            round(float(v), 6)
            for v in (history_phase1.history[key] + history_phase2.history.get(key, []))
        ]

    # Evaluate on validation dataset
    print("\n--- Evaluating on Validation Set ---")
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)

    y_true = []
    y_pred = []
    for batch_images, batch_labels in val_ds:
        preds = model.predict(batch_images, verbose=0)
        y_true.extend(np.argmax(batch_labels.numpy(), axis=1).tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())

    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_acc * 100:.2f}%")
    print("Confusion Matrix:")
    for row in cm:
        print(row)

    # Save artifacts
    model_path = MODEL_DIR / "plant_model.keras"
    class_names_path = MODEL_DIR / "class_names.json"
    history_path = MODEL_DIR / "training_history.json"
    eval_path = MODEL_DIR / "evaluation_results.json"

    model.save(model_path)
    class_names_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    history_path.write_text(json.dumps(combined_history, indent=2), encoding="utf-8")

    evaluation_payload = {
        "model_architecture": "MobileNetV2 (ImageNet weights + fine-tuned top 20 layers)",
        "input_size": [IMG_SIZE[0], IMG_SIZE[1], 3],
        "dataset_source": "PlantVillage-Dataset (spMohanty/PlantVillage-Dataset, raw/color)",
        "num_classes": num_classes,
        "class_names": class_names,
        "train_samples": int(sum(1 for _ in TRAIN_DIR.rglob("*.[jJ][pP][gG]")) + sum(1 for _ in TRAIN_DIR.rglob("*.[jJ][pP][eE][gG]")) + sum(1 for _ in TRAIN_DIR.rglob("*.[pP][nN][gG]"))),
        "val_samples": len(y_true),
        "val_loss": round(float(val_loss), 6),
        "val_accuracy": round(float(val_acc), 6),
        "confusion_matrix": cm,
        "classification_report": report,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    eval_path.write_text(json.dumps(evaluation_payload, indent=2), encoding="utf-8")
    print(f"\nSaved model to {model_path}")
    print(f"Saved evaluation results to {eval_path}")


if __name__ == "__main__":
    main()
