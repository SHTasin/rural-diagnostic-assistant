import cv2
import numpy as np
from PIL import Image

from src.config import IMAGE_CONFIG


class Preprocessor:
    def __init__(self):
        self.target_size = tuple(IMAGE_CONFIG["target_size"])
        self.clahe = cv2.createCLAHE(clipLimit=IMAGE_CONFIG["clahe_clip_limit"], tileGridSize=(8, 8))

    def process(self, image: Image.Image) -> np.ndarray:
        img_array = np.array(image.convert("RGB"))
        img_array = self._resize(img_array)
        img_array = self._normalize_stain(img_array)
        return img_array

    def _resize(self, img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, self.target_size, interpolation=cv2.INTER_LANCZOS4)

    def _normalize_stain(self, img: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self.clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)

    def quality_check(self, img: np.ndarray) -> tuple[bool, str]:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mean_brightness = np.mean(gray)
        if mean_brightness < IMAGE_CONFIG["min_luminance"]:
            return False, "Image too dark: consider adjusting microscope lighting"
        focus_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        if focus_score < IMAGE_CONFIG["focus_threshold"]:
            return False, "Image out of focus: refocus microscope before capture"
        return True, "OK"

    def extract_patches(self, img: np.ndarray, patch_size: int = 224, stride: int = 112) -> list[np.ndarray]:
        patches = []
        h, w = img.shape[:2]
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                patch = img[y:y + patch_size, x:x + patch_size]
                patches.append(patch)
        if not patches:
            patches.append(cv2.resize(img, (patch_size, patch_size)))
        return patches
