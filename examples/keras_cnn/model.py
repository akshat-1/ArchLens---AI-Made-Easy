"""A small residual CNN for 32x32 RGB images (CIFAR-10), written with Keras subclassing.

Contains intentional bugs marked with `# BUG: <CODE>` so the ArchLens linter can be checked.
"""

import keras
from keras import layers


class ConvBlock(layers.Layer):
    """Conv -> BatchNorm -> ReLU, optionally added back onto its input."""

    def __init__(self, filters, stride=1, residual=False, **kwargs):
        super().__init__(**kwargs)
        self.residual = residual
        self.conv = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False)
        self.bn = layers.BatchNormalization()
        self.act = layers.ReLU()

    def call(self, x, training=False):
        y = self.act(self.bn(self.conv(x), training=training))
        return x + y if self.residual else y


class SmallCNN(keras.Model):
    def __init__(self, num_classes=10, width=32, **kwargs):
        super().__init__(**kwargs)
        self.stem = ConvBlock(width)
        self.stage1 = [ConvBlock(width, residual=True) for _ in range(2)]
        self.down = ConvBlock(2 * width, stride=2)
        self.stage2 = [ConvBlock(2 * width, residual=True) for _ in range(2)]
        self.pool = layers.GlobalAveragePooling2D()
        self.proj = layers.Dense(128)  # BUG: UNUSED_LAYER
        self.drop = layers.Dropout(0.2)
        self.head = layers.Dense(num_classes)

    def call(self, x, training=False):
        x = self.stem(x, training=training)
        for block in self.stage1:
            x = block(x, training=training)
        x = self.down(x, training=training)
        for block in self.stage2:
            x = block(x, training=training)
        x = self.pool(x)
        x = self.drop(x, training=True)  # BUG: KERAS_TRAINING_HARDCODED
        return self.head(x)
