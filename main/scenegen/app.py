"""Scene library generator (ZeroGPU). Text-to-image with FLUX.2 [klein] 4B.

One endpoint, /generate: a JSON list of prompts in, JPEG files plus a JSON report out.
Deployed as its own private Space because Cobra's vendored diffusers fork predates FLUX.2.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import gradio as gr
import spaces  # must be imported before torch on ZeroGPU (sorted order keeps it there)
import torch
from diffusers import Flux2KleinPipeline

MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
MODEL_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
MAX_PROMPTS_PER_CALL = 12
SECONDS_PER_IMAGE = 5

PIPE = Flux2KleinPipeline.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=torch.bfloat16)
PIPE.to("cuda")


def _duration(prompts_json, width, height, steps, seed) -> int:
    return int(min(120, 20 + len(json.loads(prompts_json)) * SECONDS_PER_IMAGE * max(1, int(steps) / 4)))


@spaces.GPU(duration=_duration)
def _generate_on_gpu(prompts_json, width, height, steps, seed):
    prompts = json.loads(prompts_json)
    t0 = time.perf_counter()
    images, per_image = [], []
    for i, prompt in enumerate(prompts):
        t = time.perf_counter()
        image = PIPE(
            prompt=prompt,
            width=int(width),
            height=int(height),
            guidance_scale=1.0,
            num_inference_steps=int(steps),
            generator=torch.Generator(device="cuda").manual_seed(int(seed) + i),
        ).images[0]
        images.append(image)
        per_image.append(round(time.perf_counter() - t, 3))
    info = {
        "gpu_function_seconds": round(time.perf_counter() - t0, 3),
        "per_image_seconds": per_image,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "gpu_name": torch.cuda.get_device_name(0),
    }
    return images, info


def generate(prompts_json: str, width: int = 1024, height: int = 1024, steps: int = 4, seed: int = 0):
    prompts = json.loads(prompts_json)
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
        raise gr.Error("prompts_json must be a non-empty JSON list of strings")
    if len(prompts) > MAX_PROMPTS_PER_CALL:
        raise gr.Error(f"At most {MAX_PROMPTS_PER_CALL} prompts per call")
    images, info = _generate_on_gpu(prompts_json, width, height, steps, seed)
    out = Path(tempfile.mkdtemp(prefix="scenes_"))
    files = []
    for i, image in enumerate(images):
        path = out / f"{i:03d}.jpg"
        image.save(path, quality=92)
        files.append(str(path))
    info.update({"model": MODEL_ID, "revision": MODEL_REVISION, "width": width, "height": height, "steps": steps})
    return files, json.dumps(info, indent=2)


with gr.Blocks(title="Scene Library Generator") as demo:
    prompts_json = gr.Code(label="Prompts (JSON list)", language="json", value='["anime background art, a quiet park"]')
    with gr.Row():
        width = gr.Number(1024, precision=0, label="Width")
        height = gr.Number(1024, precision=0, label="Height")
        steps = gr.Number(4, precision=0, label="Steps")
        seed = gr.Number(0, precision=0, label="Seed")
    run = gr.Button("Generate", variant="primary")
    files = gr.File(label="Images", file_count="multiple")
    report = gr.Code(label="Report", language="json")
    run.click(generate, [prompts_json, width, height, steps, seed], [files, report], api_name="generate")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch()
