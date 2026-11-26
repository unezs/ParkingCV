"""Sample the Open-Space Parking dataset and convert its class order."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from download_sample import fetch
from train_detector import ROOT

REPO = "bermalA/open-space-parking-dataset"
REVISION = "d4ea8d0afed823665c70102190641f2de28b6603"
SOURCE = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/"
SPLITS = {"train": 144, "valid": 32, "test": 36}
NEAR_DUPLICATE_DISTANCE = 12


def image_fingerprint(photo):
    small = cv2.resize(photo, (17, 16), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes())


def near_duplicate(fingerprint, others):
    return any((fingerprint ^ value).bit_count() <= NEAR_DUPLICATE_DISTANCE for value in others)


def load_pair(image_name):
    label_name = image_name.replace("/images/", "/labels/").removesuffix(".jpg") + ".txt"
    raw = fetch(SOURCE + image_name, 1_000_000)
    photo = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if photo is None:
        raise ValueError(f"Invalid image: {image_name}")
    fingerprint = image_fingerprint(photo)
    labels = []
    for row in fetch(SOURCE + label_name, 100_000).decode().splitlines():
        if not row.strip():
            continue
        status, *coordinates = row.split()
        if status not in ("0", "1"):
            raise ValueError(f"Unexpected label: {label_name}")
        if len(coordinates) >= 6 and len(coordinates) % 2 == 0:
            corners = np.clip(np.asarray(coordinates, dtype=float).reshape(-1, 2), 0, 1)
            lower, upper = corners.min(axis=0), corners.max(axis=0)
            if np.any(lower >= upper):
                continue
            center, size = (lower + upper) / 2, upper - lower
            coordinates = [f"{value:.6f}" for value in (*center, *size)]
        if len(coordinates) != 4:
            raise ValueError(f"Unexpected coordinates: {label_name}")
        labels.append(" ".join([str(1 - int(status)), *coordinates]))
    return Path(image_name).name, raw, "\n".join(labels), fingerprint


def main():
    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1",
                            2_000_000))
    paths = {item["path"] for item in tree["tree"] if item["type"] == "blob"}
    output = ROOT / "data/detector"
    holdouts = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for split in ("test", "valid", "train"):
            paths_with_labels = sorted(
                path for path in paths if path.startswith(f"{split}/images/") and path.endswith(".jpg")
                and path.replace("/images/", "/labels/").removesuffix(".jpg") + ".txt" in paths
            )
            count = SPLITS[split]
            if len(paths_with_labels) < count:
                raise ValueError(f"Expected at least {count} labeled {split} frames")
            selected = [paths_with_labels[(2 * i + 1) * len(paths_with_labels) // (2 * count)]
                        for i in range(count)]
            folder = f"{split}_open"
            images, labels = output / "images" / folder, output / "labels" / folder
            if split != "test":
                images.mkdir(parents=True, exist_ok=True)
                labels.mkdir(parents=True, exist_ok=True)
            saved = 0
            for filename, raw, annotation, fingerprint in pool.map(load_pair, selected):
                if split == "train" and near_duplicate(fingerprint, holdouts):
                    continue
                if split != "train":
                    holdouts.append(fingerprint)
                if split == "test":
                    continue
                (images / filename).write_bytes(raw)
                (labels / Path(filename).with_suffix(".txt").name).write_text(annotation, encoding="utf-8")
                saved += 1
            if split != "test":
                print(f"{folder}: {saved}/{count} images", flush=True)


if __name__ == "__main__":
    main()
