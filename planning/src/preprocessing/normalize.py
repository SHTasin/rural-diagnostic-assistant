import cv2
import numpy as np
from PIL import Image

from src.config import IMAGE_CONFIG


class Preprocessor:
    def __init__(self):
        self.target_size = IMAGE_CONFIG["target_size"]
        self.clahe = cv2.createCLAHE(clipLimit=IMAGE_CONFIG["clahe_clip_limit"])

    def process(self, image: Image.Image) -> np.ndarray:
        img_array = np.array(image.convert("RGB"))
        img_array = self._resize(img_array)
        img_array = self._normalize_color(img_array)
        img_array = self._enhance_contrast(img_array)
        return img_array

    def _resize(self, img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, self.target_size, interpolation=cv2.INTER_LANCZOS4)

    def _normalize_color(self, img: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    def _enhance_contrast(self, img: np.ndarray) -> np.ndarray:
        return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

    def quality_check(self, img: np.ndarray) -> tuple[bool, str]:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mean_brightness = np.mean(gray)
        if mean_brightness < IMAGE_CONFIG["min_luminance"]:
            return False, "Image too dark"
        focus_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if focus_score < IMAGE_CONFIG["focus_threshold"]:
            return False, "Image out of focus"
        return True, "OK"
