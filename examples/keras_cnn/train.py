"""Train SmallCNN on CIFAR-10 with Keras compile() / fit()."""

import keras

from model import SmallCNN


def main():
    (x_train, y_train), _ = keras.datasets.cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0

    model = SmallCNN(num_classes=10, width=32)
    schedule = keras.optimizers.schedules.CosineDecay(
        1e-4, decay_steps=8000, warmup_target=2e-3, warmup_steps=500
    )
    optimizer = keras.optimizers.AdamW(learning_rate=schedule, weight_decay=0.05, clipnorm=1.0)  # BUG: NORM_WEIGHT_DECAY
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    model.fit(x_train, y_train, batch_size=128, epochs=20, validation_split=0.1)
    model.save("small_cnn.keras")


if __name__ == "__main__":
    main()
