"""Builder designs that, between them, use every block and option (shared by the tests)."""

from __future__ import annotations


def L(i, t, **params):
    extra = {k: params.pop(k) for k in ("residual", "repeat") if k in params}
    return {"id": f"l{i}", "type": t, "params": params, **extra}


KITCHEN = {
    "vision": {"input": {"kind": "image", "dims": [3, 24, 24]}, "layers": [
        L(1, "Conv2D", filters=3, residual=True), L(2, "BatchNorm"), L(3, "Activation", fn="gelu"),
        L(4, "Conv2D", filters=16, kernel=3, stride=2, padding="valid"), L(5, "MaxPool2D", pool=2),
        L(6, "Upsample2D", scale=2), L(7, "ConvTranspose2D", filters=8, kernel=2, stride=2), L(8, "AvgPool2D", pool=2),
        L(9, "Activation", fn="silu"), L(10, "GlobalMaxPool"), L(11, "Dense", units=12), L(12, "Dropout", rate=0.1),
        L(13, "Activation", fn="softmax")]},
    "flatten": {"input": {"kind": "image", "dims": [1, 8, 8]}, "layers": [
        L(1, "Conv2D", filters=4), L(2, "Activation", fn="relu"), L(3, "Flatten"), L(4, "Dense", units=3)]},
    "sequence": {"input": {"kind": "seq", "dims": [20, 12]}, "layers": [
        L(1, "Conv1D", filters=16, kernel=3), L(2, "MaxPool1D", pool=2), L(3, "BatchNorm"), L(4, "LayerNorm"),
        L(5, "PositionalEmbedding", mode="sinusoidal", max_len=64),
        L(6, "SelfAttention", heads=1, causal=True, residual=True, repeat=2), L(7, "SelfAttention", heads=4),
        L(8, "GRU", units=8, bidirectional=True), L(9, "SimpleRNN", units=6, return_sequences=False),
        L(10, "Dense", units=4, bias=False)]},
    "text": {"input": {"kind": "tokens", "dims": [16], "vocab_size": 50}, "layers": [
        L(1, "Embedding", dim=32), L(2, "PositionalEmbedding", mode="learned", max_len=16),
        L(3, "TransformerBlock", heads=4, mlp_ratio=2, causal=True, repeat=2), L(4, "LSTM", units=24,
        return_sequences=False), L(5, "Dense", units=3)]},
    "graph": {"input": {"kind": "nodes", "dims": [10, 8]}, "layers": [
        L(1, "GraphSAGE", units=16), L(2, "LayerNorm"), L(3, "GraphConv", units=16, residual=True),
        L(4, "Activation", fn="elu"), L(5, "GlobalAvgPool"), L(6, "Dense", units=2)]},
    "tabular": {"input": {"kind": "vec", "dims": [9]}, "layers": [
        L(1, "Dense", units=32), L(2, "BatchNorm"), L(3, "Activation", fn="leaky_relu"),
        L(4, "Dense", units=32, residual=True), L(5, "Activation", fn="tanh"), L(6, "Dense", units=32, repeat=2,
        residual=True), L(7, "Activation", fn="sigmoid"), L(8, "Dense", units=1)]},
}
RECURRENT = {"sequence", "text"}  # Keras/Flax RNNs use one bias vector: param counts differ by design


def all_designs():
    from archlens.scratch.model import STARTERS

    out = {f"starter_{k}": {"input": v["input"], "layers": v["layers"]} for k, v in STARTERS.items() if k != "blank"}
    out.update(KITCHEN)
    return out
