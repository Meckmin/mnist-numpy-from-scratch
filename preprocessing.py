from typing import Optional
import numpy as np
import cv2

def convert_grayscale(img: np.ndarray) -> np.ndarray:
    # img shape = (800, 800, 4)
    return img[:,:,0]

def invert_colors(img: np.ndarray) -> np.ndarray:
    return 255 - img

def is_nonempty(img: np.ndarray) -> bool:
    return np.any(img)

def crop(img: np.ndarray) -> np.ndarray:
    rows, cols = np.any(img, axis=1), np.any(img, axis=0)
    rows_true, cols_true = np.where(rows)[0], np.where(cols)[0]
    top, bottom, left, right = rows_true[0], rows_true[-1], cols_true[0], cols_true[-1]
    return img[top : bottom + 1, left : right + 1]

def resize(img: np.ndarray) -> np.ndarray:
    ratio = np.max(img.shape) / 20
    short_leg = (np.ceil(np.min(img.shape) / ratio)).astype(int)
    short_leg = max(min(short_leg, 20), 1)
    h, w = img.shape
    if h > w:
        return cv2.resize(img, (short_leg, 20), interpolation=cv2.INTER_AREA)
    else:
        return cv2.resize(img, (20, short_leg), interpolation=cv2.INTER_AREA)

def pad_to_28(img: np.ndarray) -> np.ndarray:
    canvas = np.zeros((28, 28), dtype=np.uint8)
    h, w = img.shape
    top, left = (28 - h) // 2, (28 - w) // 2
    canvas[top:top + h, left:left + w] = img
    return canvas

def center_by_mass(img: np.ndarray) -> np.ndarray:
    total = img.sum()
    idx = np.arange(28)
    cy = (img.sum(axis=1) * idx).sum() / total
    cx = (img.sum(axis=0) * idx).sum() / total
    dy, dx = round(14 - cy), round(14 - cx)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (28, 28), borderValue=0)

def normalize(img: np.ndarray) -> np.ndarray:
    return np.reshape(img, (1, 784)) / 255

def preprocess(img: np.ndarray) -> Optional[np.ndarray]:
    first_steps = (
        convert_grayscale,
        invert_colors
    )

    last_steps = (
        crop,
        resize,
        pad_to_28,
        center_by_mass,
        normalize
    )

    for step in first_steps:
        img = step(img)

    if is_nonempty(img):
        for step in last_steps:
            img = step(img)
        return img
    else:
        return None

if __name__  == "__main__":
    full_white = np.full((800, 800, 4), 255, dtype=np.uint8) # full white, empty image
    result = preprocess(full_white)
    print("EMPTY IMAGE")
    print(f"dtype: {result}")

    full_white[300:500, 390:410] = (0, 0, 0, 255) # draw a rectangle in the center
    result = preprocess(full_white)
    print("WITH RECTANGLE")
    print(f"shape: {result.shape}, dtype: {result.dtype}, min: {result.min()}, max: {result.max()}")


















