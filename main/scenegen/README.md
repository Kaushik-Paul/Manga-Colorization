---
title: Manga Scene Library Generator
sdk: gradio
sdk_version: 5.49.1
python_version: "3.12"
app_file: app.py
pinned: false
---

Private one-off tool for Manga-Colorization: generates the people-free colored scene
library (`main/colorizer/assets/library/`) with FLUX.2 [klein] 4B (Apache-2.0) on ZeroGPU.
Driven by `main/scripts/generate_library.py`; deployed with
`main/scripts/deploy_space.py --target scenegen`.
