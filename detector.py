"""Run the ONNX parking detector on one image."""

import cv2
import numpy as np
import onnxruntime as ort

CONFIDENCE = 0.24
OCCUPIED_CONFIDENCE = 0.28
NMS_IOU = 0.50
PROPOSAL_THRESHOLD = 0.04


class ParkingDetector:
    def __init__(self, weights):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(weights), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = model_input.shape[-1]

    def _view(self, image, size, flip):
        height, width = image.shape[:2]
        scale = size / max(width, height)
        columns, rows = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.size - columns) // 2, (self.size - rows) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        resized = cv2.resize(image, (columns, rows))
        canvas[top:top + rows, left:left + columns] = resized[:, ::-1] if flip else resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        predictions = self.session.run(None, {self.input_name: tensor})[0][0].T
        scores = predictions[:, 4:].max(axis=1)
        selected = scores > PROPOSAL_THRESHOLD
        boxes = predictions[selected, :4]
        classes = predictions[selected, 4:].argmax(axis=1)
        scores = scores[selected]
        boxes[:, :2] -= boxes[:, 2:] / 2
        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), PROPOSAL_THRESHOLD, NMS_IOU)
        boxes = boxes[keep]
        boxes[:, 2:] += boxes[:, :2]
        boxes -= [left, top, left, top]
        boxes *= [width / columns, height / rows] * 2
        if flip:
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        return np.column_stack((boxes, scores[keep], classes[keep]))

    @staticmethod
    def _merge(views):
        # Group overlapping results around the strongest boxes in original image coordinates.
        proposals = np.concatenate(views)
        if not len(proposals):
            return proposals
        boxes, scores, classes = proposals[:, :4], proposals[:, 4], proposals[:, 5]
        rects = boxes.copy()
        rects[:, 2:] -= rects[:, :2]
        keep = cv2.dnn.NMSBoxes(rects.tolist(), scores.tolist(), PROPOSAL_THRESHOLD, NMS_IOU)
        anchors = boxes[keep]
        lo = np.maximum(anchors[:, None, :2], boxes[:, :2])
        hi = np.minimum(anchors[:, None, 2:], boxes[:, 2:])
        intersection = np.maximum(hi - lo, 0).prod(axis=2)
        areas = rects[:, 2:].prod(axis=1)
        iou = intersection / (areas[keep, None] + areas - intersection)
        votes = (iou >= 0.5) & (classes[keep, None] == classes)
        weights = votes * scores
        merged = proposals[keep].copy()
        merged[:, :4] = weights @ boxes / weights.sum(axis=1, keepdims=True)
        # Reward agreement across scales while retaining strong single-view detections.
        merged[:, 4] = (scores[keep] + weights.sum(axis=1) / len(views)) / 2
        return merged[merged[:, 4].argsort()[::-1]]

    def predict(self, image, confidence=CONFIDENCE, occupied_confidence=OCCUPIED_CONFIDENCE):
        height, width = image.shape[:2]
        views = [self._view(image, size, flip) for size in (self.size, round(self.size * 5 / 6))
                 for flip in (False, True)]
        detections = []
        for x, y, right, bottom, score, occupied in self._merge(views):
            if score < (occupied_confidence if occupied else confidence):
                continue
            box = np.clip([x, y, right, bottom], 0, [width - 1, height - 1] * 2)
            x1, y1, x2, y2 = map(round, box)
            if x2 > x1 and y2 > y1:
                detections.append(((x1, y1, x2, y2), int(occupied)))
        return detections
