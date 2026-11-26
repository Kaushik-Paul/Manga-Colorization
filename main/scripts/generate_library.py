"""Generate the generic color library on the private scenegen Space (spends ZeroGPU quota).

Sets:
  scenes  people-free settings with varied palettes (rooms, streets, nature, day/night).
          Gives backgrounds their own colors instead of the cover's.
  people  generic anime characters with varied hair/outfit colors, for side characters
          that never appear in a series reference. Optional: may cost some consistency.

Writes main/colorizer/assets/library/<set>/NNN_<slug>.jpg plus library.json (prompts,
seeds, model revision) for provenance. FLUX.2 [klein] 4B outputs are Apache-2.0.

Usage:
    uv run python -m main.scripts.generate_library --sets scenes people
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

from main.colorizer.library import LIBRARY_DIR

STYLE = (
    "full-color anime illustration in the style of a colored manga page, clean ink line art, "
    "cel shading, rich varied colors, detailed"
)
SCENE_SUFFIX = "background art, empty scene, no people, no characters, no text"
SCENES = [
    "cozy bedroom with wooden floor, pastel bedsheets and a warm desk lamp",
    "modern apartment living room with a teal sofa, plants and large windows",
    "traditional Japanese tatami room with sliding shoji doors and a low table",
    "bright kitchen with white cabinets, orange tiles and fruit on the counter",
    "bathroom with blue mosaic tiles, a bathtub and fluffy towels",
    "elegant hotel room with a large bed, beige walls and city lights outside",
    "office with desks, computers, gray carpet and potted plants",
    "school classroom with green chalkboard, wooden desks and afternoon sun",
    "school hallway with lockers and windows on one side",
    "library with tall bookshelves full of colorful books",
    "cafe interior with brick walls, wooden tables and hanging lamps",
    "izakaya restaurant at night with red lanterns and a wooden counter",
    "convenience store aisle with colorful shelves at night",
    "commuter train interior with green seats and hanging straps",
    "dim bar at night with purple and blue neon lights",
    "hospital room with a white bed, light green curtains and a window",
    "gym with exercise machines and red mats",
    "indoor hot spring bath with stone tiles and steam",
    "clothing boutique with racks of colorful dresses",
    "apartment entrance hallway with a shoe rack and a wooden door",
    "busy city street in daytime with shops, signs and blue sky",
    "city street at night with neon signs reflecting on wet asphalt",
    "quiet residential street with houses, power lines and a clear sky",
    "park with blooming pink cherry blossom trees and a bench",
    "tropical beach in summer with turquoise water and white sand",
    "lush green mountain forest with sunlight through the trees",
    "rainy town street with umbrellas stand and gray clouds",
    "snowy town at dusk with warm glowing windows",
    "orange and purple sunset sky over city rooftops",
    "starry night sky with a full moon over a hill",
    "school rooftop with a chain-link fence and a blue summer sky",
    "train station platform in the evening with yellow lines",
    "Shinto shrine with a red torii gate and stone lanterns",
    "countryside rice fields with green hills and a farmhouse",
    "river bank with grass, a bridge and golden afternoon light",
    "amusement park with a ferris wheel and colorful lights at night",
    "outdoor swimming pool with blue water and lounge chairs",
    "flower garden with roses, tulips and a white fence",
    "apartment balcony overlooking the city at twilight",
    "autumn park path covered with red and orange maple leaves",
]
PEOPLE_SUFFIX = "single character, full body, simple light background, no text"
PEOPLE = [
    "young woman with long black hair, red blouse and navy skirt",
    "young woman with short brown bob hair, yellow sweater and jeans",
    "young woman with long blonde hair, light blue summer dress",
    "young woman with pink twin tails, white and purple school uniform",
    "woman with wavy auburn hair, green cardigan and beige pants",
    "woman with dark ponytail, gray office suit and white shirt",
    "young woman with silver hair, black hoodie and red sneakers",
    "woman with chestnut hair in a bun, floral apron over an orange dress",
    "young man with short black hair, white t-shirt and blue jacket",
    "young man with messy brown hair, green hoodie and khaki pants",
    "man with short gray hair and beard, dark blue business suit and red tie",
    "young man with blond hair, black school gakuran uniform",
    "man with black slicked hair, brown leather jacket and jeans",
    "middle-aged man with glasses, beige sweater and brown trousers",
    "young man with dark blue hair, purple yukata",
    "woman with long red hair, emerald green evening dress",
]
SETS = {"scenes": (SCENES, SCENE_SUFFIX), "people": (PEOPLE, PEOPLE_SUFFIX)}
WIDTH, HEIGHT = 832, 1216  # ~1 MP, close to a manga page's aspect ratio
SAVE_SIZE = (704, 1024)
CHUNK = 10


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", default=os.environ.get("HF_SCENEGEN_SPACE_ID"), help="default <user>/manga-scenegen")
    parser.add_argument("--sets", nargs="+", default=["scenes"], choices=sorted(SETS))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=LIBRARY_DIR)
    args = parser.parse_args()

    from gradio_client import Client
    from huggingface_hub import HfApi, get_token

    token = os.environ.get("HF_TOKEN") or get_token()
    space = args.space or f"{HfApi(token=token).whoami()['name']}/manga-scenegen"
    client = Client(space, hf_token=token, verbose=False)
    manifest_path = args.out / "library.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for set_name in args.sets:
        subjects, suffix = SETS[set_name]
        folder = args.out / set_name
        folder.mkdir(parents=True, exist_ok=True)
        entries, gpu_total = [], 0.0
        for start in range(0, len(subjects), CHUNK):
            batch = subjects[start : start + CHUNK]
            prompts = [f"{STYLE}, {subject}, {suffix}" for subject in batch]
            seed = args.seed + start
            t = time.time()
            files, report_json = client.predict(
                json.dumps(prompts), WIDTH, HEIGHT, args.steps, seed, api_name="/generate"
            )
            report = json.loads(report_json)
            gpu_total += report["gpu_function_seconds"]
            print(
                f"{set_name} {start}-{start + len(batch) - 1}: gpu {report['gpu_function_seconds']}s, "
                f"client {time.time() - t:.1f}s, vram {report['peak_vram_gb']} GB"
            )
            for i, (f, subject, prompt) in enumerate(zip(files, batch, prompts, strict=True)):
                idx = start + i
                name = f"{idx:03d}_{slug(subject)}.jpg"
                src = f if isinstance(f, str) else f["path"]
                Image.open(src).convert("RGB").resize(SAVE_SIZE, Image.LANCZOS).save(folder / name, quality=88)
                entries.append({"file": name, "prompt": prompt, "seed": seed + i})
        manifest[set_name] = {
            "model": report["model"],
            "revision": report["revision"],
            "size": [WIDTH, HEIGHT],
            "steps": args.steps,
            "gpu_function_seconds": round(gpu_total, 1),
            "images": entries,
        }
        print(f"{set_name}: {len(entries)} images, {gpu_total:.1f}s GPU -> {folder}")
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
