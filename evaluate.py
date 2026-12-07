import numpy as np
import data_loader
from train import train
from nn.serialization import save, load

if __name__ == "__main__":
    X_train, Y_train, X_val, Y_val, X_test, Y_test = data_loader.load_mnist()
    model, history = train(X_train, Y_train, X_val, Y_val, 0.5, 128, 20)

    save(model, "weights/model.npz")
    new_model = load("weights/model.npz")

    test_acc = 100 * np.mean(model.predict(X_test) == np.argmax(Y_test, axis=1))
    new_test_acc = 100 * np.mean(new_model.predict(X_test) == np.argmax(Y_test, axis=1))

    assert test_acc == new_test_acc, "Different test accuracies"
    assert np.allclose(new_model.forward(X_val), model.forward(X_val), atol=1e-5), "Different logits"

    diff = np.abs(new_model.forward(X_val) - model.forward(X_val)).max()
    print(f"Test logit differences: {diff}")
    print(f"Test dataset accuracy: %{test_acc}")

