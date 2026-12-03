"""A small MLP-Mixer for 32x32 RGB images in Flax (linen): both `setup()` and `@nn.compact` styles.

Contains intentional bugs marked with `# BUG: <CODE>` so the ArchLens linter can be checked.
"""

import flax.linen as nn
import jax.numpy as jnp


class MlpBlock(nn.Module):
    """Dense -> GELU -> Dense, back to the input width."""

    hidden: int

    @nn.compact
    def __call__(self, x):
        d = x.shape[-1]
        return nn.Dense(d)(nn.gelu(nn.Dense(self.hidden)(x)))


class MixerBlock(nn.Module):
    """Token mixing across patches, then channel mixing; both residual."""

    tokens_hidden: int
    channels_hidden: int

    def setup(self):
        self.norm1 = nn.LayerNorm()
        self.token_mlp = MlpBlock(self.tokens_hidden)
        self.norm2 = nn.LayerNorm()
        self.channel_mlp = MlpBlock(self.channels_hidden)
        self.gate = nn.Dense(self.channels_hidden)  # BUG: UNUSED_LAYER

    def __call__(self, x):
        y = jnp.swapaxes(self.norm1(x), 1, 2)
        x = x + jnp.swapaxes(self.token_mlp(y), 1, 2)
        return x + self.channel_mlp(self.norm2(x))


class Mixer(nn.Module):
    num_classes: int = 10
    patch: int = 4
    dim: int = 128
    depth: int = 4

    @nn.compact
    def __call__(self, images, train: bool = False):
        x = nn.Conv(self.dim, (self.patch, self.patch), strides=(self.patch, self.patch), name="stem")(images)
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        for i in range(self.depth):
            x = MixerBlock(64, 4 * self.dim, name=f"block_{i}")(x)
        x = nn.LayerNorm(name="pre_head_norm")(x)
        x = jnp.mean(x, axis=1)
        x = nn.Dropout(0.1, deterministic=not train)(x)
        return nn.Dense(self.num_classes, name="head")(x)
