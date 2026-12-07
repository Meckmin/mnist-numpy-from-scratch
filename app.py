import os
import cv2
import gradio as gr
import preprocessing
from nn.serialization import load
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(PROJECT_DIR, "weights", "model.npz")
model = load(WEIGHTS_PATH)

def predict(sketch_data):
    if sketch_data is None or sketch_data["composite"] is None:
        return {}, None

    img = sketch_data["composite"]
    preprocessed_img = preprocessing.preprocess(img)
    proba = model.predict_proba(preprocessed_img)

    displayed_img = (np.reshape(preprocessed_img, (28, 28)) * 255).astype(np.uint8)
    displayed_img = cv2.resize(displayed_img, (280, 280), interpolation=cv2.INTER_NEAREST)

    return {str(idx): float(prob) for idx, prob in enumerate(proba[0])}, displayed_img

def main():
    demo = gr.Interface(
        fn=predict,
        inputs=gr.Sketchpad(type="numpy", label="Draw a digit (0–9)"),
        outputs=[gr.Label(num_top_classes=3, label="Prediction"),
                 gr.Image(label="What the model sees (28×28)")],
        title="Handwritten Digit Recognition | NumPy from Scratch",
        description=(
            "Draw a digit and the model will guess it. "
            "The neural network (784 → 128 → 10) was built and trained using only NumPy: "
            "no PyTorch, no TensorFlow. 98.05% accuracy on the MNIST test set. "
            "The image on the right shows your drawing after preprocessing, "
            "exactly as the model sees it. "
            "[GitHub](https://github.com/Meckmin/mnist-numpy-from-scratch)"
        ),
        flagging_mode="never",
    )
    demo.launch()

if __name__ == "__main__":
    main()
