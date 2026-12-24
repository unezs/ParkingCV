"""Train the two-class parking detector from prepared YOLO-format data."""

import argparse
import json
import os
import random
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np

from parking import read_image, read_spaces

ROOT = Path(__file__).resolve().parents[1]
SIZE = 512
EXPORT_SIZE = 768


def save_frame(output, split, name, image, spaces):
    height, width = image.shape[:2]
    labels = []
    for points, occupied in spaces:
        if occupied not in (0, 1):
            continue
        corners = np.asarray(points, dtype=float)
        corners = np.clip(corners, 0, [width, height])
        minimum, maximum = corners.min(axis=0), corners.max(axis=0)
        if np.any(maximum <= minimum):
            continue
        center = (minimum + maximum) / 2 / [width, height]
        size = (maximum - minimum) / [width, height]
        labels.append(f"{int(occupied)} " + " ".join(f"{value:.6f}" for value in (*center, *size)))
    for folder in ("images", "labels"):
        (output / folder / split).mkdir(parents=True, exist_ok=True)
    scale = min(1, 960 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
    _, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (output / "images" / split / (name + ".jpg")).write_bytes(jpeg.tobytes())
    (output / "labels" / split / (name + ".txt")).write_text("\n".join(labels), encoding="utf-8")


def prepare_acpds(archive_path, output):
    with ZipFile(archive_path) as archive:
        index = next(name for name in archive.namelist() if name.endswith("/annotations.json")
                     or name == "annotations.json")
        parent = PurePosixPath(index).parent
        annotations = json.loads(archive.read(index))
        for source, split in (("train", "train"), ("valid", "val")):
            rows = annotations[source]
            for name, points, occupancy in zip(rows["file_names"], rows["rois_list"],
                                                rows["occupancy_list"], strict=True):
                data = archive.read(str(parent / "images" / name))
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                height, width = image.shape[:2]
                polygons = np.asarray(points).reshape(-1, 4, 2) * [width, height]
                save_frame(output, split, "acpds_" + Path(name).stem, image,
                           zip(polygons, occupancy, strict=True))


def prepare_pklot(source, output, split="train"):
    frames = sorted(path for path in source.rglob("*.jpg") if path.with_suffix(".xml").exists())
    selected = random.Random(42).sample(frames, min(48, len(frames)))
    for frame in selected:
        save_frame(output, split, "pklot_" + frame.stem, read_image(frame),
                   read_spaces(frame.with_suffix(".xml")))
    return len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acpds", type=Path, default=ROOT / "data/acpds.zip")
    parser.add_argument("--pklot", type=Path, default=ROOT / "data/PUCPR")
    parser.add_argument("--weights", type=str, default=str(ROOT / "data/yolo11n.pt"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--size", type=int, default=SIZE)
    parser.add_argument("--freeze", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--warmup", type=float, default=3)
    parser.add_argument("--degrees", type=float, default=0)
    parser.add_argument("--extra-pklot", type=Path)
    parser.add_argument("--extra-split", action="append", default=[],
                        help="Additional prepared subdirectory under data/detector/images and labels")
    parser.add_argument("--extra-val-split", action="append", default=[],
                        help="Additional prepared validation subdirectory")
    parser.add_argument("--name", default="parking")
    parser.add_argument("--output", type=Path, default=ROOT / "model")
    parser.add_argument("--prepared", action="store_true",
                        help="Reuse images and labels already prepared in data/detector")
    args = parser.parse_args()

    config_dir = ROOT / "data/ultralytics"
    config_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    import torch
    from ultralytics import YOLO, settings

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    settings.update({"sync": False})
    dataset = ROOT / "data/detector"
    if args.prepared:
        if not all(any((dataset / "images" / split).glob("*.jpg")) for split in ("train", "val")):
            parser.error("Подготовленная выборка data/detector отсутствует или неполна.")
    else:
        prepare_acpds(args.acpds, dataset)
        prepare_pklot(args.pklot, dataset)
    train_paths = ["images/train"]
    if args.extra_pklot:
        if not prepare_pklot(args.extra_pklot, dataset, split="train_extra"):
            parser.error("Для дополнительной камеры нужны пары JPG и XML.")
        train_paths.append("images/train_extra")
    for split in args.extra_split + args.extra_val_split:
        photos = list((dataset / "images" / split).glob("*.jpg"))
        if not photos or any(not (dataset / "labels" / split / photo.with_suffix(".txt").name).is_file()
                             for photo in photos):
            parser.error(f"В дополнительной выборке {split} нужны изображения и метки.")
    train_paths.extend(f"images/{split}" for split in args.extra_split)
    val_paths = ["images/val", *(f"images/{split}" for split in args.extra_val_split)]
    train_count = sum(len(list((dataset / path).glob("*.jpg"))) for path in train_paths)
    print(f"Training frames: {train_count}", flush=True)
    config = dataset / "dataset.yaml"
    config.write_text(f"path: {dataset.as_posix()}\ntrain: {json.dumps(train_paths)}\nval: {json.dumps(val_paths)}\n"
                      "names: [free, occupied]\n", encoding="utf-8")

    model = YOLO(args.weights)
    model.train(data=str(config), epochs=args.epochs, imgsz=args.size, batch=8, device=args.device,
                workers=0, freeze=args.freeze, mosaic=0.25, close_mosaic=3,
                optimizer="AdamW", lr0=args.lr, warmup_epochs=args.warmup, degrees=args.degrees,
                plots=False, project=str(ROOT / "data/runs"),
                name=args.name)
    best = YOLO(str(model.trainer.best))
    onnx = best.export(format="onnx", imgsz=EXPORT_SIZE, device="cpu", simplify=False, opset=17)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    weights = output / "detector.onnx"
    shutil.copyfile(onnx, weights)
    print(f"Model exported to {weights}")


if __name__ == "__main__":
    main()
