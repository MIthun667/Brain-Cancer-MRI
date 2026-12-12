import cv2
import numpy as np
from PIL import Image
from torchvision import transforms

def apply_gaussian_noise(image, severity=1):
    """Adds Gaussian noise."""
    c = [0.08, 0.12, 0.18][severity-1]
    img = np.array(image) / 255.0
    noise = np.random.normal(loc=0.0, scale=c, size=img.shape)
    img = np.clip(img + noise, 0, 1) * 255
    return Image.fromarray(img.astype(np.uint8))

def apply_gaussian_blur(image, severity=1):
    """Adds Gaussian blur."""
    c = [1, 2, 3][severity-1]
    img = np.array(image)
    blurred = cv2.GaussianBlur(img, (2*c+1, 2*c+1), 0)
    return Image.fromarray(blurred)

def apply_brightness(image, severity=1):
    """Adjusts brightness."""
    c = [0.1, 0.2, 0.3][severity-1]
    img = np.array(image) / 255.0
    img = np.clip(img + c, 0, 1) * 255
    return Image.fromarray(img.astype(np.uint8))

def apply_contrast(image, severity=1):
    """Adjusts contrast."""
    c = [0.4, 0.2, 0.1][severity-1]
    img = np.array(image) / 255.0
    mean = np.mean(img)
    img = np.clip((img - mean) * c + mean, 0, 1) * 255
    return Image.fromarray(img.astype(np.uint8))

def apply_jpeg_compression(image, severity=1):
    """Adds JPEG compression artifacts."""
    c = [25, 18, 10][severity-1]
    img = np.array(image)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), c]
    result, encimg = cv2.imencode('.jpg', img, encode_param)
    decimg = cv2.imdecode(encimg, 1)
    return Image.fromarray(decimg)

def apply_resolution(image, severity=1):
    """Reduces image resolution."""
    c = [0.5, 0.3, 0.1][severity-1]
    img = np.array(image)
    h, w = img.shape[:2]
    low_res = cv2.resize(img, (int(w*c), int(h*c)), interpolation=cv2.INTER_LINEAR)
    res_img = cv2.resize(low_res, (w, h), interpolation=cv2.INTER_NEAREST)
    return Image.fromarray(res_img)

CORRUPTION_MAP = {
    "gaussian_noise": apply_gaussian_noise,
    "gaussian_blur": apply_gaussian_blur,
    "brightness": apply_brightness,
    "contrast": apply_contrast,
    "jpeg_compression": apply_jpeg_compression,
    "resolution": apply_resolution
}

class CorruptedDataset(transforms.Compose):
    """A wrapper for dataset to apply corruptions."""
    def __init__(self, corruption_type, severity):
        self.corruption_type = corruption_type
        self.severity = severity
        self.corruption_fn = CORRUPTION_MAP[corruption_type]
        
    def __call__(self, img):
        img = self.corruption_fn(img, self.severity)
        return img
