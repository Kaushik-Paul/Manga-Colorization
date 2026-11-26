# Vendored third-party code

`diffusers/` is the `src/diffusers` package from the Cobra fork
(https://github.com/zhuang2002/Cobra, commit `48d6168838e05fbb707f393441219069aa33733b`,
diffusers `0.31.0.dev0`), licensed Apache-2.0 (see `LICENSE-cobra`).

It adds `CausalSparseDiTModel`, `CausalSparseDiTControlModel`, `CobraPixArtAlphaPipeline`
and a VAE that exposes hidden states for guided super-resolution.

Local modifications (keep this list current):
1. `pipelines/cobra/pipeline_cobra_pixart.py`: prompt tensors load from `$COBRA_PROMPT_DIR`
   (set by `main/colorizer/cobra.py`) instead of the CWD-relative `./prompt_tensor`;
   removed a debug `print`.

`main/colorizer/cobra.py` puts `main/vendor` at the front of `sys.path`, so this copy shadows
any `diffusers` installed in the environment. Do not install `diffusers` from PyPI for the Space.
