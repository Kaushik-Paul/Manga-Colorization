"""Create (if needed) a ZeroGPU Gradio Space and upload code to it.

Targets:
  app       README.md, requirements.txt and main/ (the colorization app)
  scenegen  main/scenegen/ only (the one-off color library generator)
Test pages, outputs, .env and caches never leave the machine.

Usage:
    uv run python -m main.scripts.deploy_space                      # app, HF_SPACE_ID from .env
    uv run python -m main.scripts.deploy_space --target scenegen    # HF_SCENEGEN_SPACE_ID or <user>/manga-scenegen
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGETS = {
    "app": (PROJECT_ROOT, ["README.md", "requirements.txt", "main/**"]),
    "scenegen": (PROJECT_ROOT / "main" / "scenegen", ["README.md", "requirements.txt", "app.py"]),
}
IGNORE = ["**/__pycache__/**", "**/*.pyc", "main/weights/**", ".env", ".env.*"]
ZERO_GPU_HARDWARE = "zero-a10g"  # Hub's flavor id for ZeroGPU, whatever GPU currently backs it


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", choices=sorted(TARGETS), default="app")
    parser.add_argument("--repo-id", help="default: HF_SPACE_ID (app) / HF_SCENEGEN_SPACE_ID (scenegen)")
    parser.add_argument("--message", help="commit message")
    args = parser.parse_args()

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if not args.repo_id:
        if args.target == "app":
            args.repo_id = os.environ.get("HF_SPACE_ID")
        else:
            args.repo_id = os.environ.get("HF_SCENEGEN_SPACE_ID") or f"{api.whoami()['name']}/manga-scenegen"
    if not args.repo_id:
        raise SystemExit("Pass --repo-id or set HF_SPACE_ID")
    folder, allow = TARGETS[args.target]
    if not api.repo_exists(args.repo_id, repo_type="space"):
        api.create_repo(
            args.repo_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware=ZERO_GPU_HARDWARE,
            private=True,
        )
        print(f"Created private ZeroGPU Space {args.repo_id}")
    elif not api.space_info(args.repo_id).private and args.target != "app":
        raise SystemExit(f"{args.repo_id} exists and is PUBLIC; refusing to upload. Make it private first.")
    elif args.target == "app" and not api.space_info(args.repo_id).private:
        # The app is public on purpose: every page and API is behind APP_PASSWORD (main/auth.py).
        print(f"Note: {args.repo_id} is public; make sure the APP_PASSWORD secret is set.")

    api.upload_folder(
        repo_id=args.repo_id,
        repo_type="space",
        folder_path=str(folder),
        allow_patterns=allow,
        ignore_patterns=IGNORE,
        commit_message=args.message or f"Deploy {args.target}",
    )
    print(f"Uploaded. Build logs: https://huggingface.co/spaces/{args.repo_id}?logs=build")


if __name__ == "__main__":
    main()
