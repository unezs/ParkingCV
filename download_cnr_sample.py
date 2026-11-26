"""Prepare the CNRPark-EXT training sample."""

import io
import json
import random
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from download_sample import fetch
from parking import read_image
from train_detector import ROOT, save_frame

SOURCE = "https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset/resolve/main/"
TRAIN_CAMERAS = (1, 2, 3, 4, 5, 6, 8)


def choose_images(images, count, seed):
    days = defaultdict(list)
    for image in images:
        days[tuple(image["date"])].append(image)
    rng = random.Random(seed)
    groups = list(days.values())
    rng.shuffle(groups)
    for group in groups:
        rng.shuffle(group)
    selected = []
    while len(selected) < count and groups:
        for group in groups:
            selected.append(group.pop())
            if len(selected) == count:
                break
        groups = [group for group in groups if group]
    return selected


def download_camera(camera, output, count, downloads):
    name = f"annotations/original/spots/CNRPark-EXT/cnr-camera-{camera}_spots.tar.xz"
    raw = fetch(SOURCE + name, 1_000_000)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:xz") as archive:
        annotation = next(member for member in archive.getmembers() if member.name.endswith(".json"))
        data = json.load(archive.extractfile(annotation))

    spaces_by_image = defaultdict(list)
    for space in data["annotations"]:
        x, y, width, height = space["bbox"]
        spaces_by_image[space["image_id"]].append(([(x, y), (x + width, y + height)],
                                                   space["category_id"]))
    selected = choose_images(data["images"], count, camera + 42)
    split = "train_cnr"

    def download_frame(frame):
        filename = frame["file_name"]
        stem = f"cnr{camera}_{Path(filename).stem}"
        image_path = output / "images" / split / (stem + ".jpg")
        if image_path.is_file() and (output / "labels" / split / (stem + ".txt")).is_file():
            return

        raw_image = fetch(SOURCE + quote(filename), 2_000_000)
        image = cv2.imdecode(np.frombuffer(raw_image, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (frame["height"], frame["width"]):
            raise ValueError(f"Unexpected image size or format: {filename}")
        save_frame(output, split, stem, image, spaces_by_image[frame["id"]])

    list(downloads.map(download_frame, selected))
    print(f"camera {camera}: {len(selected)} {split} images", flush=True)


def prepare_background(output):
    rng = random.Random(42)
    for camera in (2, 3, 4, 5, 6, 8):
        frames = sorted((output / "images/train_cnr").glob(f"cnr{camera}_*.jpg"))
        rng.shuffle(frames)
        count = 0
        for frame in frames:
            image = read_image(frame)
            height, width = image.shape[:2]
            label = output / "labels/train_cnr" / frame.with_suffix(".txt").name
            targets = [line.split()[1:] for line in label.read_text(encoding="utf-8").splitlines()]
            targets = np.asarray(targets, dtype=float).reshape(-1, 4)
            centers, sizes = targets[:, :2], targets[:, 2:] / 2
            boxes = np.column_stack((centers - sizes, centers + sizes)) * [width, height, width, height]
            crop_w, crop_h = round(0.30 * width), round(0.23 * height)
            positions = [(x, y) for x in range(0, width - crop_w + 1, 48)
                         for y in range(height // 3, height - crop_h + 1, 48)]
            rng.shuffle(positions)
            for x, y in positions:
                hits = ((boxes[:, 0] < x + crop_w + 5) & (boxes[:, 2] > x - 5)
                        & (boxes[:, 1] < y + crop_h + 5) & (boxes[:, 3] > y - 5))
                if not np.any(hits):
                    crop = image[y:y + crop_h, x:x + crop_w]
                    save_frame(output, "train_cnr", "background_" + frame.stem, crop, [])
                    count += 1
                    break
            if count == 4:
                break


def main():
    output = ROOT / "data/detector"
    with ThreadPoolExecutor(max_workers=10) as downloads, ThreadPoolExecutor(max_workers=4) as cameras:
        list(cameras.map(lambda camera: download_camera(camera, output, 18, downloads), TRAIN_CAMERAS))
    prepare_background(output)


if __name__ == "__main__":
    main()
