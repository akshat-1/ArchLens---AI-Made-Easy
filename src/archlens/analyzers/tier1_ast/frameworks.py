"""Framework profiles: what a "model class" looks like in PyTorch, Keras and Flax.

Tier 1 runs the same build-then-call analysis for every framework; a profile only says which
base classes mark a model, which method builds the layers and which one runs the forward pass.

    torch       nn.Module             build: __init__   call: forward
    keras       keras.Model / Layer   build: __init__   call: call
    flax        flax.linen.Module     build: setup      call: __call__  (@nn.compact: layers inline)
    nnx         flax.nnx.Module       build: __init__   call: __call__
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str  # torch | keras | flax | nnx
    label: str  # shown to people
    build: str
    call: str
    auto_tracks_lists: bool  # plain python lists of layers are registered automatically


PROFILES: dict[str, Profile] = {
    "torch": Profile("torch", "PyTorch", "__init__", "forward", False),
    "keras": Profile("keras", "TensorFlow / Keras", "__init__", "call", True),
    "flax": Profile("flax", "JAX / Flax (linen)", "setup", "__call__", True),
    "nnx": Profile("nnx", "JAX / Flax (nnx)", "__init__", "__call__", True),
}
# IR / UI framework family
FAMILY = {"torch": "pytorch", "keras": "tensorflow", "flax": "jax", "nnx": "jax"}

MODULE_BASES: dict[str, str] = {
    "torch.nn.Module": "torch",
    "torch.nn.modules.module.Module": "torch",
    "keras.Model": "keras",
    "keras.Layer": "keras",
    "keras.layers.Layer": "keras",
    "keras.engine.base_layer.Layer": "keras",
    "keras.engine.training.Model": "keras",
    "tensorflow.Module": "keras",
    "flax.linen.Module": "flax",
    "flax.nnx.Module": "nnx",
}


def normalize_framework_ref(ref: str) -> str:
    """Public spellings of the same class: ``tf.keras.layers.Dense`` == ``keras.layers.Dense``."""
    for pre in ("tensorflow.keras.", "tensorflow.python.keras.", "tf_keras.", "keras.src.", "keras.api."):
        if ref.startswith(pre):
            ref = "keras." + ref[len(pre):]
            break
    if ref.startswith("keras.models.") and ref.count(".") == 2:
        ref = "keras." + ref[len("keras.models."):]  # keras.models.Sequential -> keras.Sequential
    if ref.startswith("flax.linen.") and ref.count(".") > 2:
        ref = "flax.linen." + ref.rsplit(".", 1)[-1]  # flax.linen.linear.Dense -> flax.linen.Dense
    if ref.startswith("flax.nnx.") and ref.count(".") > 2:
        ref = "flax.nnx." + ref.rsplit(".", 1)[-1]
    if ref.startswith("flax.experimental.nnx."):
        ref = "flax.nnx." + ref.rsplit(".", 1)[-1]
    return ref


def framework_of(ref: str | None) -> str | None:
    """Framework a fully-qualified (normalized) ref belongs to."""
    if not ref:
        return None
    if ref.startswith("torch."):
        return "torch"
    if ref.startswith(("keras.", "tensorflow.")):
        return "keras"
    if ref.startswith("flax.linen."):
        return "flax"
    if ref.startswith("flax.nnx."):
        return "nnx"
    if ref.startswith(("jax.", "optax.")):
        return "flax"
    return None


def profile(name: str | None) -> Profile:
    return PROFILES.get(name or "torch", PROFILES["torch"])
