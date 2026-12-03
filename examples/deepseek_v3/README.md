# DeepSeek-V3 (bundled ArchLens example)

The inference code of [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) (`inference/`),
copied unchanged with its MIT license (`LICENSE`, © 2023 DeepSeek). No weights are included: ArchLens
reads the code, so the 671B-parameter model is analyzed without downloading or loading anything.

`.archlens.toml` selects the V3 configuration (`configs/config_671B.json`): `generate.py` reads its
config from a `--config` path at run time, which static analysis can't follow.

What ArchLens shows here:

- Multi-head Latent Attention (`MLA`) and DeepSeekMoE: 3 dense layers, then 58 MoE layers with 256
  routed experts (8 active) and 1 shared expert each.
- 671,067,257,432 parameters, from static analysis alone (the same count as the meta-device trace).
- A real lint: the `.tolist()` on expert counts in `MoE.forward` forces a device-to-host sync.
