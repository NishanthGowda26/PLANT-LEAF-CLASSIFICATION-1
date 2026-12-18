"""
Dataset Downloader for PlantGuard AI
Downloads a curated, balanced subset of real leaf images from the official
PlantVillage-Dataset GitHub repository (spMohanty/PlantVillage-Dataset)
and splits them into train/ and val/ directories (80/20 split).
"""

import concurrent.futures
import json
import os
import random
import urllib.request
from pathlib import Path

from PIL import Image

GITHUB_CONTENTS_API = (
    "https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color/{class_name}"
)

SELECTED_CLASSES = [
    "Apple___Apple_scab",
    "Apple___healthy",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___healthy",
]

IMAGES_PER_CLASS = 150
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"


def fetch_file_list(class_name: str) -> list[dict]:
    url = GITHUB_CONTENTS_API.format(class_name=urllib.request.quote(class_name))
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "PlantGuardAI-Dataset-Downloader/1.0",
            "Accept": "application/vnd.github.v3+json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected GitHub API response for {class_name}: {data}")
    return [
        item
        for item in data
        if item.get("type") == "file"
        and item.get("name", "").lower().endswith((".jpg", ".jpeg", ".png"))
        and item.get("download_url")
    ]


def download_and_verify(task: tuple[str, Path]) -> bool:
    download_url, dest_path = task
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        download_url,
        headers={"User-Agent": "PlantGuardAI-Dataset-Downloader/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        content = resp.read()
    tmp_path = dest_path.with_suffix(".tmp")
    tmp_path.write_bytes(content)
    # Verify valid image using Pillow before committing
    with Image.open(tmp_path) as img:
        img.verify()
    tmp_path.replace(dest_path)
    return True


def main() -> None:
    random.seed(RANDOM_SEED)
    summary = {
        "source": "https://github.com/spMohanty/PlantVillage-Dataset (raw/color)",
        "images_per_class": IMAGES_PER_CLASS,
        "train_ratio": TRAIN_RATIO,
        "classes": {},
    }

    all_tasks: list[tuple[str, Path]] = []

    for cls in SELECTED_CLASSES:
        print(f"Fetching file index for {cls}...")
        files = fetch_file_list(cls)
        if len(files) < IMAGES_PER_CLASS:
            raise RuntimeError(
                f"Class {cls} only has {len(files)} images, expected >= {IMAGES_PER_CLASS}"
            )
        files_sorted = sorted(files, key=lambda x: x["name"])
        random.shuffle(files_sorted)
        chosen = files_sorted[:IMAGES_PER_CLASS]

        split_idx = int(len(chosen) * TRAIN_RATIO)
        train_files = chosen[:split_idx]
        val_files = chosen[split_idx:]

        for item in train_files:
            all_tasks.append((item["download_url"], TRAIN_DIR / cls / item["name"]))
        for item in val_files:
            all_tasks.append((item["download_url"], VAL_DIR / cls / item["name"]))

        summary["classes"][cls] = {
            "total_available_in_api": len(files),
            "downloaded": len(chosen),
            "train": len(train_files),
            "val": len(val_files),
        }

    print(f"Downloading and verifying {len(all_tasks)} images across {len(SELECTED_CLASSES)} classes...")
    completed = 0
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(download_and_verify, task) for task in all_tasks]
        for fut in concurrent.futures.as_completed(futures):
            try:
                fut.result()
                completed += 1
            except Exception as exc:
                failed += 1
                print(f"Warning: failed downloading image: {exc}")
            if (completed + failed) % 100 == 0 or (completed + failed) == len(all_tasks):
                print(f"Progress: {completed}/{len(all_tasks)} verified (failed: {failed})")

    summary_path = DATASET_DIR / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Dataset ready at {DATASET_DIR}. Summary saved to {summary_path}.")


if __name__ == "__main__":
    main()
