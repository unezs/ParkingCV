"""Run the ONNX parking detector on one image."""

import cv2
import numpy as np
import onnxruntime as ort

CONFIDENCE = 0.20
OCCUPIED_CONFIDENCE = 0.30
NMS_IOU = 0.50


class ParkingDetector:
    def __init__(self, weights):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(weights), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.size = model_input.shape[-1]

    def predict(self, image, confidence=CONFIDENCE, occupied_confidence=OCCUPIED_CONFIDENCE):
        height, width = image.shape[:2]
        scale = self.size / max(width, height)
        columns, rows = max(1, round(width * scale)), max(1, round(height * scale))
        left, top = (self.size - columns) // 2, (self.size - rows) // 2
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        canvas[top:top + rows, left:left + columns] = cv2.resize(image, (columns, rows))
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255

        predictions = self.session.run(None, {self.input_name: tensor})[0][0].T
        classes = predictions[:, 4:].argmax(axis=1)
        scores = predictions[:, 4:].max(axis=1)
        confident = scores >= np.where(classes == 1, occupied_confidence, confidence)
        classes, scores = classes[confident], scores[confident]
        boxes = predictions[confident, :4]
        boxes[:, :2] -= boxes[:, 2:] / 2
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(),
                                   min(confidence, occupied_confidence), NMS_IOU)

        detections = []
        for index in indices:
            x, y, box_width, box_height = boxes[index]
            x1 = round(np.clip((x - left) * width / columns, 0, width - 1))
            y1 = round(np.clip((y - top) * height / rows, 0, height - 1))
            x2 = round(np.clip((x + box_width - left) * width / columns, 0, width - 1))
            y2 = round(np.clip((y + box_height - top) * height / rows, 0, height - 1))
            if x2 > x1 and y2 > y1:
                detections.append(((x1, y1, x2, y2), int(classes[index])))
        return detections
