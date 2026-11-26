"""Create (if needed) a PRIVATE ZeroGPU Gradio Space and upload this project to it.

Only README.md, requirements.txt and main/ are uploaded; test pages, outputs, .env
and caches never leave the machine.

Usage:
    uv run python -m main.scripts.deploy_space --repo-id <user>/manga-colorization-probe
    (or set HF_SPACE_ID in .env)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALLOW = ["README.md", "requirements.txt", "main/**"]
IGNORE = ["**/__pycache__/**", "**/*.pyc", "main/weights/**", ".env", ".env.*"]
ZERO_GPU_HARDWARE = "zero-a10g"  # Hub's flavor id for ZeroGPU, whatever GPU currently backs it


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", default=os.environ.get("HF_SPACE_ID"))
    parser.add_argument("--message", default="Deploy feasibility probe")
    args = parser.parse_args()
    if not args.repo_id:
        raise SystemExit("Pass --repo-id or set HF_SPACE_ID")

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if not api.repo_exists(args.repo_id, repo_type="space"):
        api.create_repo(
            args.repo_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware=ZERO_GPU_HARDWARE,
            private=True,
        )
        print(f"Created private ZeroGPU Space {args.repo_id}")
    elif not api.space_info(args.repo_id).private:
        raise SystemExit(f"{args.repo_id} exists and is PUBLIC; refusing to upload. Make it private first.")

    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="space",
        folder_path=str(PROJECT_ROOT),
        allow_patterns=ALLOW,
        ignore_patterns=IGNORE,
        commit_message=args.message,
    )
    print(f"Uploaded. Build logs: https://huggingface.co/spaces/{args.repo_id}?logs=build")


if __name__ == "__main__":
    main()
