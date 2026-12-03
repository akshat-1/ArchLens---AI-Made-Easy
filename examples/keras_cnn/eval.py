"""Evaluate a trained SmallCNN on the CIFAR-10 test split."""

import keras

from model import SmallCNN  # noqa: F401  (registers the class for load_model)


def main():
    _, (x_test, y_test) = keras.datasets.cifar10.load_data()
    model = keras.models.load_model("small_cnn.keras")
    loss, acc = model.evaluate(x_test.astype("float32") / 255.0, y_test, batch_size=256)
    print(f"test accuracy: {acc:.3f}")


if __name__ == "__main__":
    main()
