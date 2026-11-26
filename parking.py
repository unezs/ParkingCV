"""Read images and parking-space polygons for training."""

import xml.etree.ElementTree as ET

import cv2
import numpy as np

def read_image(path):
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def read_spaces(path):
    for space in ET.parse(path).getroot().findall("space"):
        points = [(int(p.attrib["x"]), int(p.attrib["y"])) for p in space.findall("contour/point")]
        if len(points) < 3:
            rect = space.find("rotatedRect")
            if rect is None:
                continue
            center, size, angle = (rect.find(tag).attrib for tag in ("center", "size", "angle"))
            box = ((float(center["x"]), float(center["y"])),
                   (float(size["w"]), float(size["h"])), float(angle["d"]))
            points = cv2.boxPoints(box).round().astype(int).tolist()
        occupied = space.get("occupied")
        yield points, int(occupied) if occupied in ("0", "1") else None
