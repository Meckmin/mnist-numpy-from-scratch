import os
import numpy as np
import cv2
from data_loader import load_mnist
from evaluate import load
from preprocessing import preprocess

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_PATH = os.path.join(PROJECT_DIR, "weights", "model.npz")

def to_gradio_format(x_flat: np.ndarray) -> np.ndarray:
    x = np.round(np.reshape(x_flat, (28, 28)) * 255).astype(np.uint8)
    x = cv2.resize(x, (800, 800), interpolation=cv2.INTER_LINEAR)
    x = 255 - x
    gray = x
    alpha = np.full_like(gray, 255)
    return np.stack([gray, gray, gray, alpha], axis=-1)

def main(n: int = 10000):
    _, _, _, _, X_test, Y_test = load_mnist()
    model = load(WEIGHTS_PATH)
    Y_true = np.argmax(Y_test[:n], axis=1)
    test_acc = 100 * np.mean(model.predict(X_test[:n]) == Y_true)
    images = []
    for row in X_test[:n]:
        img = to_gradio_format(row)
        img = preprocess(img)
        images.append(img)
    X = np.vstack(images)
    acc = 100 * np.mean(model.predict(X) == Y_true)
    print(f"Test acc = {test_acc:.2f}%, Raw = {acc:.2f}%")

if __name__ == "__main__":
    main()