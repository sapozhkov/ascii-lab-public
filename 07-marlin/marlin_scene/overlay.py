"""Convert measured outlines to masks for the camera fit."""
from pathlib import Path

import cv2
import numpy as np


MASKS = Path(__file__).with_name("tracking") / "silhouettes.json"


def reference_mask(annotation, size):
    mask = np.zeros(size[::-1], np.uint8)
    for polygon in annotation["polygons"]:
        points = np.rint(np.array(polygon) * size - 0.5).astype(np.int32)
        if len(points) >= 3:
            cv2.fillPoly(mask, [points], 1)
    return mask


def mask_in_source(mask, size, height):
    h, w = mask.shape
    sx, sy = size[0] / w, size[1] / height
    matrix = np.array([[sx, 0, 0], [0, sy, (height - h) * .5 * sy]])
    return cv2.warpAffine(mask.astype(np.uint8), matrix, size, flags=cv2.INTER_NEAREST)
