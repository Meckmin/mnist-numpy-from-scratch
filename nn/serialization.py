import numpy as np
from nn.dense import Dense
from nn.model import Model
from nn.relu import ReLU
from nn.softmax_cross_entropy import SoftmaxCrossEntropy

def save(model, path) -> None:
    layers_with_param = {}

    count = 1
    for layer in model.layers:
        if hasattr(layer, "W"):
            layers_with_param[f"W{count}"] = layer.W
            layers_with_param[f"b{count}"] = layer.b
            count += 1
    np.savez(path, **{k: v.astype(np.float32) for k, v in layers_with_param.items()})

def load(path) -> Model:
    # assumes a relu between every pair of consecutive dense layers and no activation after the last one
    layers = []
    with np.load(path) as data:
        for param in data:
            weight = data[param]
            if "W" in param:
                if len(layers) != 0:
                    layers.append(ReLU())
                layers.append(Dense(*weight.shape))
        new_model = Model(layers, SoftmaxCrossEntropy())

        count = 1
        for layer in new_model.layers:
            if hasattr(layer, "W"):
                layer.W = data[f"W{count}"]
                layer.b = data[f"b{count}"]
                count += 1
    return new_model