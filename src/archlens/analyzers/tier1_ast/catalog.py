"""Static catalog of torch layers: op_type + positional constructor parameter names."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LayerInfo:
    op_type: str
    params: tuple[str, ...]  # positional constructor parameter names
    container: bool = False
    inplace_capable: bool = False


_CONV = ("in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups", "bias")
_CONVT = ("in_channels", "out_channels", "kernel_size", "stride", "padding", "output_padding", "groups", "bias", "dilation")
_BN = ("num_features", "eps", "momentum", "affine", "track_running_stats")
_POOL = ("kernel_size", "stride", "padding")

TORCH_LAYERS: dict[str, LayerInfo] = {
    "Linear": LayerInfo("Linear", ("in_features", "out_features", "bias")),
    "LazyLinear": LayerInfo("Linear", ("out_features", "bias")),
    "Bilinear": LayerInfo("Linear", ("in1_features", "in2_features", "out_features", "bias")),
    "Conv1d": LayerInfo("Conv", _CONV),
    "Conv2d": LayerInfo("Conv", _CONV),
    "Conv3d": LayerInfo("Conv", _CONV),
    "ConvTranspose1d": LayerInfo("ConvTranspose", _CONVT),
    "ConvTranspose2d": LayerInfo("ConvTranspose", _CONVT),
    "ConvTranspose3d": LayerInfo("ConvTranspose", _CONVT),
    "LayerNorm": LayerInfo("Norm", ("normalized_shape", "eps", "elementwise_affine", "bias")),
    "RMSNorm": LayerInfo("Norm", ("normalized_shape", "eps", "elementwise_affine")),
    "GroupNorm": LayerInfo("Norm", ("num_groups", "num_channels", "eps", "affine")),
    "BatchNorm1d": LayerInfo("BatchNorm", _BN),
    "BatchNorm2d": LayerInfo("BatchNorm", _BN),
    "BatchNorm3d": LayerInfo("BatchNorm", _BN),
    "SyncBatchNorm": LayerInfo("BatchNorm", _BN),
    "InstanceNorm1d": LayerInfo("Norm", _BN),
    "InstanceNorm2d": LayerInfo("Norm", _BN),
    "InstanceNorm3d": LayerInfo("Norm", _BN),
    "MultiheadAttention": LayerInfo(
        "Attention", ("embed_dim", "num_heads", "dropout", "bias", "add_bias_kv", "add_zero_attn", "kdim", "vdim", "batch_first")
    ),
    "TransformerEncoderLayer": LayerInfo("TransformerLayer", ("d_model", "nhead", "dim_feedforward", "dropout", "activation")),
    "TransformerEncoder": LayerInfo("TransformerStack", ("encoder_layer", "num_layers", "norm")),
    "TransformerDecoder": LayerInfo("TransformerStack", ("decoder_layer", "num_layers", "norm")),
    "TransformerDecoderLayer": LayerInfo("TransformerLayer", ("d_model", "nhead", "dim_feedforward", "dropout", "activation")),
    "Embedding": LayerInfo("Embedding", ("num_embeddings", "embedding_dim", "padding_idx")),
    "Dropout": LayerInfo("Dropout", ("p", "inplace"), inplace_capable=True),
    "Dropout1d": LayerInfo("Dropout", ("p", "inplace"), inplace_capable=True),
    "Dropout2d": LayerInfo("Dropout", ("p", "inplace"), inplace_capable=True),
    "Dropout3d": LayerInfo("Dropout", ("p", "inplace"), inplace_capable=True),
    "AlphaDropout": LayerInfo("Dropout", ("p", "inplace"), inplace_capable=True),
    "Identity": LayerInfo("Identity", ()),
    "Flatten": LayerInfo("Reshape", ("start_dim", "end_dim")),
    "Unflatten": LayerInfo("Reshape", ("dim", "unflattened_size")),
    "PixelShuffle": LayerInfo("Reshape", ("upscale_factor",)),
    "PixelUnshuffle": LayerInfo("Reshape", ("downscale_factor",)),
    "Upsample": LayerInfo("Upsample", ("size", "scale_factor", "mode", "align_corners")),
    "MaxPool1d": LayerInfo("Pool", _POOL),
    "MaxPool2d": LayerInfo("Pool", _POOL),
    "MaxPool3d": LayerInfo("Pool", _POOL),
    "AvgPool1d": LayerInfo("Pool", _POOL),
    "AvgPool2d": LayerInfo("Pool", _POOL),
    "AvgPool3d": LayerInfo("Pool", _POOL),
    "AdaptiveAvgPool1d": LayerInfo("Pool", ("output_size",)),
    "AdaptiveAvgPool2d": LayerInfo("Pool", ("output_size",)),
    "AdaptiveAvgPool3d": LayerInfo("Pool", ("output_size",)),
    "AdaptiveMaxPool2d": LayerInfo("Pool", ("output_size",)),
    "ReLU": LayerInfo("Activation", ("inplace",), inplace_capable=True),
    "ReLU6": LayerInfo("Activation", ("inplace",), inplace_capable=True),
    "LeakyReLU": LayerInfo("Activation", ("negative_slope", "inplace"), inplace_capable=True),
    "ELU": LayerInfo("Activation", ("alpha", "inplace"), inplace_capable=True),
    "SELU": LayerInfo("Activation", ("inplace",), inplace_capable=True),
    "CELU": LayerInfo("Activation", ("alpha", "inplace"), inplace_capable=True),
    "SiLU": LayerInfo("Activation", ("inplace",), inplace_capable=True),
    "Hardswish": LayerInfo("Activation", ("inplace",), inplace_capable=True),
    "Hardsigmoid": LayerInfo("Activation", ("inplace",), inplace_capable=True),
    "Mish": LayerInfo("Activation", ("inplace",), inplace_capable=True),
    "GELU": LayerInfo("Activation", ("approximate",)),
    "PReLU": LayerInfo("Activation", ("num_parameters", "init")),
    "Tanh": LayerInfo("Activation", ()),
    "Sigmoid": LayerInfo("Activation", ()),
    "Softplus": LayerInfo("Activation", ("beta", "threshold")),
    "Softmax": LayerInfo("Softmax", ("dim",)),
    "LogSoftmax": LayerInfo("Softmax", ("dim",)),
    "Sequential": LayerInfo("Container", (), container=True),
    "ModuleList": LayerInfo("Container", ("modules",), container=True),
    "ModuleDict": LayerInfo("Container", ("modules",), container=True),
    "LSTM": LayerInfo("RNN", ("input_size", "hidden_size", "num_layers")),
    "GRU": LayerInfo("RNN", ("input_size", "hidden_size", "num_layers")),
    "RNN": LayerInfo("RNN", ("input_size", "hidden_size", "num_layers")),
}

# Loss modules: recognized in recipes, not treated as architecture layers.
TORCH_LOSSES = {
    "CrossEntropyLoss", "MSELoss", "L1Loss", "SmoothL1Loss", "HuberLoss", "BCELoss",
    "BCEWithLogitsLoss", "NLLLoss", "KLDivLoss", "CTCLoss", "CosineEmbeddingLoss",
    "MarginRankingLoss", "TripletMarginLoss", "PoissonNLLLoss", "GaussianNLLLoss",
}
FUNCTIONAL_LOSSES = {
    "cross_entropy", "mse_loss", "l1_loss", "smooth_l1_loss", "huber_loss", "binary_cross_entropy",
    "binary_cross_entropy_with_logits", "nll_loss", "kl_div", "cosine_embedding_loss",
}

# Functional ops that become op nodes in the graph (torch.nn.functional.* / torch.*).
FUNCTIONAL_OPS: dict[str, str] = {
    "relu": "Activation", "relu6": "Activation", "gelu": "Activation", "silu": "Activation",
    "leaky_relu": "Activation", "elu": "Activation", "mish": "Activation", "sigmoid": "Activation",
    "tanh": "Activation", "softplus": "Activation", "hardswish": "Activation",
    "softmax": "Softmax", "log_softmax": "Softmax",
    "scaled_dot_product_attention": "Attention",
    "layer_norm": "Norm", "group_norm": "Norm", "batch_norm": "BatchNorm", "rms_norm": "Norm",
    "normalize": "Norm",
    "dropout": "Dropout", "dropout2d": "Dropout",
    "interpolate": "Upsample", "upsample": "Upsample",
    "avg_pool2d": "Pool", "max_pool2d": "Pool", "adaptive_avg_pool2d": "Pool",
    "adaptive_avg_pool1d": "Pool", "avg_pool1d": "Pool", "max_pool1d": "Pool",
    "linear": "Linear", "conv2d": "Conv", "conv1d": "Conv", "embedding": "Embedding",
    "pad": "Pad", "matmul": "MatMul", "bmm": "MatMul", "einsum": "MatMul", "baddbmm": "MatMul",
    "cat": "Concat", "concat": "Concat", "stack": "Concat",
    "flatten": "Reshape", "reshape": "Reshape",
}
# Tensor methods.
TENSOR_METHOD_OPS: dict[str, str] = {
    "reshape": "Reshape", "view": "Reshape", "flatten": "Reshape", "permute": "Reshape",
    "transpose": "Reshape", "unflatten": "Reshape",
    "contiguous": "Contiguous",
    "softmax": "Softmax", "relu": "Activation", "sigmoid": "Activation", "tanh": "Activation",
    "matmul": "MatMul",
}
# Tensor methods that are shape-only / cheap pass-throughs (no node created).
PASS_THROUGH_METHODS = {
    "unsqueeze", "squeeze", "expand", "expand_as", "repeat", "chunk", "split", "unbind",
    "float", "half", "bfloat16", "to", "type_as", "type", "clone", "detach", "mean", "sum",
    "max", "min", "norm", "abs", "neg", "exp", "log", "sqrt", "rsqrt", "pow", "clamp", "masked_fill",
    "narrow", "roll", "flip", "gather", "index_select", "mul", "add", "sub", "div", "t", "T",
}
HOST_SYNC_METHODS = {"item", "cpu", "numpy", "tolist"}
INPLACE_FUNCTIONAL = {"relu_", "relu6_", "silu_", "elu_", "leaky_relu_", "hardswish_", "dropout_"}
SHAPE_ATTRS = {"shape", "ndim", "dtype", "device", "is_cuda", "requires_grad"}
SHAPE_METHODS = {
    "size", "dim", "numel", "nelement", "element_size", "get_device", "is_floating_point",
    "is_complex", "is_contiguous", "is_signed", "stride", "data_ptr",
}


def torch_layer(class_ref: str | None) -> LayerInfo | None:
    """Look up a fully-qualified ref like ``torch.nn.Conv2d``."""
    if not class_ref:
        return None
    if class_ref.startswith("torch.nn.") or class_ref.startswith("torch.nn.modules."):
        return TORCH_LAYERS.get(class_ref.rsplit(".", 1)[-1])
    return None


def is_torch_module_base(ref: str | None) -> bool:
    if not ref:
        return False
    if ref in ("torch.nn.Module", "torch.nn.modules.module.Module"):
        return True
    info = torch_layer(ref)
    return info is not None
