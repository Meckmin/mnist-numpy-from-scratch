import json
import os
import numpy as np
from nn.serialization import load

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(PROJECT_DIR, "weights", "model.npz")
OUT_DIR = os.path.join(PROJECT_DIR, "docs")

def export_params():
    manifest = {"params": []}
    chunks = []
    offset = 0
    with np.load(WEIGHTS_PATH) as data:
        for name in data.files:
            arr = data[name].astype("<f4")
            shape = list(arr.shape)
            if name.startswith("b"):
                shape = [arr.size]
            manifest["params"].append({"name": name, "shape": shape, "offset": offset})
            chunks.append(arr.ravel())
            offset += arr.size

    np.concatenate(chunks).tofile(os.path.join(OUT_DIR, "weights.bin"))
    with open(os.path.join(OUT_DIR, "weights.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"weights.bin: {offset} floats ({offset * 4 / 1024:.0f} KB)")


def export_selftest(n=5):
    model = load(WEIGHTS_PATH)
    rng = np.random.default_rng(0)
    X = np.round(rng.random((n, 784)), 4)
    probs = model.predict_proba(X)
    with open(os.path.join(OUT_DIR, "selftest.json"), "w") as f:
        json.dump({"inputs": X.tolist(), "probs": probs.tolist()}, f)
    print(f"selftest.json: {n} test vectors")


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    export_params()
    export_selftest()
