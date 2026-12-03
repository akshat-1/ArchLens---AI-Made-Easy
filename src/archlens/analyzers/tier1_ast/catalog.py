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



# ----------------------------------------------------------------------------- Keras
_KCONV = ("filters", "kernel_size", "strides", "padding", "data_format", "dilation_rate", "groups", "activation", "use_bias")
_KCONVT = ("filters", "kernel_size", "strides", "padding", "output_padding", "data_format", "dilation_rate", "activation", "use_bias")
_KPOOL = ("pool_size", "strides", "padding")
_KRNN = ("units", "activation")
KERAS_LAYERS: dict[str, LayerInfo] = {
    "Dense": LayerInfo("Linear", ("units", "activation", "use_bias")),
    "EinsumDense": LayerInfo("Linear", ("equation", "output_shape", "activation", "bias_axes")),
    "Conv1D": LayerInfo("Conv", _KCONV), "Conv2D": LayerInfo("Conv", _KCONV), "Conv3D": LayerInfo("Conv", _KCONV),
    "Convolution1D": LayerInfo("Conv", _KCONV), "Convolution2D": LayerInfo("Conv", _KCONV),
    "SeparableConv1D": LayerInfo("Conv", _KCONV), "SeparableConv2D": LayerInfo("Conv", _KCONV),
    "DepthwiseConv1D": LayerInfo("Conv", ("kernel_size", "strides", "padding", "depth_multiplier")),
    "DepthwiseConv2D": LayerInfo("Conv", ("kernel_size", "strides", "padding", "depth_multiplier")),
    "Conv1DTranspose": LayerInfo("ConvTranspose", _KCONVT), "Conv2DTranspose": LayerInfo("ConvTranspose", _KCONVT),
    "Conv3DTranspose": LayerInfo("ConvTranspose", _KCONVT),
    "LayerNormalization": LayerInfo("Norm", ("axis", "epsilon", "center", "scale")),
    "RMSNormalization": LayerInfo("Norm", ("axis", "epsilon")),
    "GroupNormalization": LayerInfo("Norm", ("groups", "axis", "epsilon", "center", "scale")),
    "UnitNormalization": LayerInfo("Norm", ("axis",)),
    "BatchNormalization": LayerInfo("BatchNorm", ("axis", "momentum", "epsilon", "center", "scale")),
    "MultiHeadAttention": LayerInfo("Attention", ("num_heads", "key_dim", "value_dim", "dropout", "use_bias", "output_shape")),
    "GroupQueryAttention": LayerInfo("Attention", ("head_dim", "num_query_heads", "num_key_value_heads", "dropout", "use_bias")),
    "Attention": LayerInfo("Attention", ("use_scale", "score_mode", "dropout")),
    "AdditiveAttention": LayerInfo("Attention", ("use_scale", "dropout")),
    "Embedding": LayerInfo("Embedding", ("input_dim", "output_dim")),
    "Dropout": LayerInfo("Dropout", ("rate", "noise_shape", "seed")),
    "SpatialDropout1D": LayerInfo("Dropout", ("rate",)), "SpatialDropout2D": LayerInfo("Dropout", ("rate",)),
    "SpatialDropout3D": LayerInfo("Dropout", ("rate",)), "GaussianDropout": LayerInfo("Dropout", ("rate",)),
    "AlphaDropout": LayerInfo("Dropout", ("rate",)), "GaussianNoise": LayerInfo("Dropout", ("stddev",)),
    "Identity": LayerInfo("Identity", ()),
    "Flatten": LayerInfo("Reshape", ("data_format",)), "Reshape": LayerInfo("Reshape", ("target_shape",)),
    "Permute": LayerInfo("Reshape", ("dims",)), "RepeatVector": LayerInfo("Reshape", ("n",)),
    "ZeroPadding1D": LayerInfo("Pad", ("padding",)), "ZeroPadding2D": LayerInfo("Pad", ("padding",)),
    "Cropping1D": LayerInfo("Pad", ("cropping",)), "Cropping2D": LayerInfo("Pad", ("cropping",)),
    "UpSampling1D": LayerInfo("Upsample", ("size",)), "UpSampling2D": LayerInfo("Upsample", ("size", "data_format", "interpolation")),
    "UpSampling3D": LayerInfo("Upsample", ("size",)), "Resizing": LayerInfo("Upsample", ("height", "width", "interpolation")),
    "MaxPooling1D": LayerInfo("Pool", _KPOOL), "MaxPooling2D": LayerInfo("Pool", _KPOOL), "MaxPooling3D": LayerInfo("Pool", _KPOOL),
    "MaxPool1D": LayerInfo("Pool", _KPOOL), "MaxPool2D": LayerInfo("Pool", _KPOOL), "MaxPool3D": LayerInfo("Pool", _KPOOL),
    "AveragePooling1D": LayerInfo("Pool", _KPOOL), "AveragePooling2D": LayerInfo("Pool", _KPOOL),
    "AveragePooling3D": LayerInfo("Pool", _KPOOL), "AvgPool1D": LayerInfo("Pool", _KPOOL), "AvgPool2D": LayerInfo("Pool", _KPOOL),
    "GlobalAveragePooling1D": LayerInfo("Pool", ("data_format", "keepdims")),
    "GlobalAveragePooling2D": LayerInfo("Pool", ("data_format", "keepdims")),
    "GlobalMaxPooling1D": LayerInfo("Pool", ("data_format", "keepdims")),
    "GlobalMaxPooling2D": LayerInfo("Pool", ("data_format", "keepdims")),
    "GlobalAvgPool1D": LayerInfo("Pool", ()), "GlobalAvgPool2D": LayerInfo("Pool", ()),
    "GlobalMaxPool1D": LayerInfo("Pool", ()), "GlobalMaxPool2D": LayerInfo("Pool", ()),
    "Activation": LayerInfo("Activation", ("activation",)), "ReLU": LayerInfo("Activation", ("max_value", "negative_slope")),
    "LeakyReLU": LayerInfo("Activation", ("negative_slope",)), "PReLU": LayerInfo("Activation", ()),
    "ELU": LayerInfo("Activation", ("alpha",)), "Softmax": LayerInfo("Softmax", ("axis",)),
    "Rescaling": LayerInfo("Activation", ("scale", "offset")), "Normalization": LayerInfo("Norm", ("axis", "mean", "variance")),
    "LSTM": LayerInfo("RNN", _KRNN), "GRU": LayerInfo("RNN", _KRNN), "SimpleRNN": LayerInfo("RNN", _KRNN),
    "Bidirectional": LayerInfo("RNN", ("layer", "merge_mode")), "TimeDistributed": LayerInfo("External", ("layer",)),
    "Add": LayerInfo("Add", ()), "Subtract": LayerInfo("Sub", ()), "Multiply": LayerInfo("Mul", ()),
    "Average": LayerInfo("Add", ()), "Maximum": LayerInfo("Add", ()), "Minimum": LayerInfo("Add", ()),
    "Concatenate": LayerInfo("Concat", ("axis",)), "Dot": LayerInfo("MatMul", ("axes",)),
    "Lambda": LayerInfo("Function", ("function",)),
    "Sequential": LayerInfo("Container", ("layers",), container=True),
}

# ----------------------------------------------------------------------------- Flax
_FCONV = ("features", "kernel_size", "strides", "padding", "input_dilation", "kernel_dilation", "feature_group_count", "use_bias")
FLAX_LAYERS: dict[str, LayerInfo] = {  # flax.linen: input sizes are inferred at init
    "Dense": LayerInfo("Linear", ("features", "use_bias")),
    "DenseGeneral": LayerInfo("Linear", ("features", "axis", "batch_dims", "use_bias")),
    "Einsum": LayerInfo("Linear", ("shape", "einsum_str")),
    "Conv": LayerInfo("Conv", _FCONV), "ConvLocal": LayerInfo("Conv", _FCONV),
    "ConvTranspose": LayerInfo("ConvTranspose", ("features", "kernel_size", "strides", "padding", "kernel_dilation", "use_bias")),
    "Embed": LayerInfo("Embedding", ("num_embeddings", "features")),
    "LayerNorm": LayerInfo("Norm", ("epsilon", "dtype", "param_dtype", "use_bias", "use_scale")),
    "RMSNorm": LayerInfo("Norm", ("epsilon", "dtype", "param_dtype", "use_scale")),
    "GroupNorm": LayerInfo("Norm", ("num_groups", "group_size", "epsilon")),
    "InstanceNorm": LayerInfo("Norm", ("epsilon",)),
    "BatchNorm": LayerInfo("BatchNorm", ("use_running_average", "axis", "momentum", "epsilon")),
    "Dropout": LayerInfo("Dropout", ("rate", "broadcast_dims", "deterministic")),
    "MultiHeadDotProductAttention": LayerInfo("Attention", ("num_heads", "dtype", "param_dtype", "qkv_features", "out_features")),
    "MultiHeadAttention": LayerInfo("Attention", ("num_heads", "dtype", "param_dtype", "qkv_features", "out_features")),
    "SelfAttention": LayerInfo("Attention", ("num_heads", "dtype", "param_dtype", "qkv_features", "out_features")),
    "RNN": LayerInfo("RNN", ("cell",)), "Bidirectional": LayerInfo("RNN", ("forward_rnn", "backward_rnn")),
    "LSTMCell": LayerInfo("RNN", ("features",)), "OptimizedLSTMCell": LayerInfo("RNN", ("features",)),
    "GRUCell": LayerInfo("RNN", ("features",)), "SimpleCell": LayerInfo("RNN", ("features",)),
    "MGUCell": LayerInfo("RNN", ("features",)),
    "PReLU": LayerInfo("Activation", ("param_dtype", "negative_slope_init")),
    "Sequential": LayerInfo("Container", ("layers",), container=True),
}
NNX_LAYERS: dict[str, LayerInfo] = {  # flax.nnx: explicit input sizes, like torch
    "Linear": LayerInfo("Linear", ("in_features", "out_features", "use_bias")),
    "LinearGeneral": LayerInfo("Linear", ("in_features", "out_features", "axis", "batch_axis", "use_bias")),
    "Einsum": LayerInfo("Linear", ("einsum_str", "kernel_shape", "bias_shape")),
    "Conv": LayerInfo("Conv", ("in_features", "out_features", "kernel_size", "strides", "padding",
                               "input_dilation", "kernel_dilation", "feature_group_count", "use_bias")),
    "ConvTranspose": LayerInfo("ConvTranspose", ("in_features", "out_features", "kernel_size", "strides", "padding")),
    "Embed": LayerInfo("Embedding", ("num_embeddings", "features")),
    "LayerNorm": LayerInfo("Norm", ("num_features", "epsilon", "dtype", "param_dtype", "use_bias", "use_scale")),
    "RMSNorm": LayerInfo("Norm", ("num_features", "epsilon", "dtype", "param_dtype", "use_scale")),
    "GroupNorm": LayerInfo("Norm", ("num_features", "num_groups", "group_size", "epsilon")),
    "BatchNorm": LayerInfo("BatchNorm", ("num_features", "use_running_average", "axis", "momentum", "epsilon")),
    "Dropout": LayerInfo("Dropout", ("rate", "broadcast_dims", "deterministic")),
    "MultiHeadAttention": LayerInfo("Attention", ("num_heads", "in_features", "qkv_features", "out_features")),
    "LSTMCell": LayerInfo("RNN", ("in_features", "hidden_features")),
    "OptimizedLSTMCell": LayerInfo("RNN", ("in_features", "hidden_features")),
    "GRUCell": LayerInfo("RNN", ("in_features", "hidden_features")),
    "SimpleCell": LayerInfo("RNN", ("in_features", "hidden_features")),
    "RNN": LayerInfo("RNN", ("cell",)),
    "Sequential": LayerInfo("Container", ("layers",), container=True),
}

# Functional ops of TF / Keras / JAX, mapped onto the torch spellings above.
FRAMEWORK_OP_ALIASES: dict[str, str] = {
    "concatenate": "cat", "concat": "cat", "stack": "stack", "dot_product_attention": "scaled_dot_product_attention",
    "softmax": "softmax", "log_softmax": "log_softmax", "swish": "silu", "silu": "silu", "gelu": "gelu",
    "relu": "relu", "relu6": "relu6", "leaky_relu": "leaky_relu", "elu": "elu", "selu": "elu", "sigmoid": "sigmoid",
    "tanh": "tanh", "softplus": "softplus", "hard_swish": "hardswish", "mish": "mish",
    "max_pool": "max_pool2d", "avg_pool": "avg_pool2d", "pool": "max_pool2d", "max_pool2d": "max_pool2d",
    "avg_pool2d": "avg_pool2d", "max_pool1d": "max_pool1d", "average_pool": "avg_pool2d",
    "matmul": "matmul", "einsum": "einsum", "dot": "matmul", "reshape": "reshape", "flatten": "flatten",
    "pad": "pad", "resize": "interpolate", "image.resize": "interpolate",
    "dropout": "dropout", "layer_normalization": "layer_norm", "batch_normalization": "batch_norm",
    "rms_normalization": "rms_norm", "normalize": "normalize", "l2_normalize": "normalize",
}
# Framework-side shape-only calls that just pass tensors through.
FRAMEWORK_PASS_THROUGH = {
    "transpose", "expand_dims", "squeeze", "cast", "convert_to_tensor", "identity", "stop_gradient",
    "where", "clip", "clip_by_value", "mean", "reduce_mean", "sum", "reduce_sum", "max", "reduce_max",
    "exp", "log", "sqrt", "rsqrt", "square", "abs", "multiply", "add", "subtract", "divide", "maximum", "minimum",
    "split", "tile", "repeat", "broadcast_to", "take", "gather", "one_hot", "astype", "moveaxis", "swapaxes",
    "zeros_like", "ones_like", "cumsum", "roll", "flip", "sin", "cos", "power", "scaled_dot",
}
FRAMEWORK_HOST_SYNC = {"jax.device_get", "numpy.asarray", "numpy.array"}


def torch_layer(class_ref: str | None) -> LayerInfo | None:
    """Look up a fully-qualified ref like ``torch.nn.Conv2d``."""
    if not class_ref:
        return None
    if class_ref.startswith("torch.nn.") or class_ref.startswith("torch.nn.modules."):
        return TORCH_LAYERS.get(class_ref.rsplit(".", 1)[-1])
    return None


def layer_info(class_ref: str | None) -> LayerInfo | None:
    """Built-in layer of any supported framework (``torch.nn.Conv2d``, ``keras.layers.Dense``, ``flax.linen.Dense``)."""
    if not class_ref:
        return None
    if class_ref.startswith("torch.nn."):
        return TORCH_LAYERS.get(class_ref.rsplit(".", 1)[-1])
    tail = class_ref.rsplit(".", 1)[-1]
    if class_ref.startswith("keras.layers.") or class_ref == "keras.Sequential":
        return KERAS_LAYERS.get(tail)
    if class_ref.startswith("flax.linen."):
        return FLAX_LAYERS.get(tail)
    if class_ref.startswith("flax.nnx."):
        return NNX_LAYERS.get(tail)
    return None


def is_torch_module_base(ref: str | None) -> bool:
    if not ref:
        return False
    if ref in ("torch.nn.Module", "torch.nn.modules.module.Module"):
        return True
    info = torch_layer(ref)
    return info is not None


def module_base_framework(ref: str | None) -> str | None:
    """Framework whose model base class (or built-in layer) ``ref`` is, else None."""
    from archlens.analyzers.tier1_ast.frameworks import MODULE_BASES, framework_of

    if not ref:
        return None
    if ref in MODULE_BASES:
        return MODULE_BASES[ref]
    if layer_info(ref) is not None:
        return framework_of(ref)
    return None
