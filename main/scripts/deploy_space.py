"""Create (if needed) a ZeroGPU Gradio Space and upload code to it.

Targets:
  app       README.md, requirements.txt and main/ (the colorization app)
  scenegen  main/scenegen/ only (the one-off color library generator)
Test pages, outputs, .env and caches never leave the machine.

The Space's YAML header (title, sdk, sdk_version, app_file, ...) is not kept in README.md,
so GitHub shows a clean README. It lives in SPACE_METADATA below and is put on top of the
README only in the copy sent to the Space. Everything goes up in a single commit (one rebuild).

Usage:
    uv run python -m main.scripts.deploy_space --message "..."      # app, HF_SPACE_ID from .env
    uv run python -m main.scripts.deploy_space --dry-run            # show what would be uploaded
    uv run python -m main.scripts.deploy_space --target scenegen    # HF_SCENEGEN_SPACE_ID or <user>/manga-scenegen
"""

from __future__ import annotations

import argparse
import os
from importlib.metadata import version
from pathlib import Path

import yaml
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import filter_repo_objects

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TARGETS = {
    "app": (PROJECT_ROOT, ["README.md", "requirements.txt", "main/**"]),
    "scenegen": (PROJECT_ROOT / "main" / "scenegen", ["README.md", "requirements.txt", "app.py"]),
}
IGNORE = ["**/__pycache__/**", "**/*.pyc", "main/weights/**", ".env", ".env.*"]
ZERO_GPU_HARDWARE = "zero-a10g"  # Hub's flavor id for ZeroGPU, whatever GPU currently backs it

# Space configuration (https://huggingface.co/docs/hub/spaces-config-reference). The Gradio
# version follows the local pin in pyproject.toml, so the Space runs what tests ran against.
_COMMON = {"sdk": "gradio", "sdk_version": version("gradio"), "python_version": "3.12"}
SPACE_METADATA = {
    "app": {
        "title": "Manga Colorizer",
        "emoji": "🎨",
        "colorFrom": "indigo",
        "colorTo": "pink",
        **_COMMON,
        "app_file": "main/app.py",
        "pinned": False,
    },
    "scenegen": {"title": "Manga Scene Library Generator", **_COMMON, "app_file": "app.py", "pinned": False},
}


def space_readme(target: str) -> bytes:
    """README.md of the target with the Space's YAML header on top."""
    body = (TARGETS[target][0] / "README.md").read_text(encoding="utf-8")
    if body.startswith("---\n"):
        raise SystemExit(f"{target} README.md has its own YAML header; move it into SPACE_METADATA instead.")
    header = yaml.safe_dump(SPACE_METADATA[target], sort_keys=False, allow_unicode=True)
    return f"---\n{header}---\n\n{body}".encode()


def upload_files(target: str) -> list[str]:
    """Paths (relative to the target folder, POSIX style) that go to the Space."""
    folder, allow = TARGETS[target]
    paths = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    return list(filter_repo_objects(paths, allow_patterns=allow, ignore_patterns=IGNORE))


def commit_operations(target: str) -> list[CommitOperationAdd]:
    folder = TARGETS[target][0]
    return [
        CommitOperationAdd(path, space_readme(target) if path == "README.md" else folder / path)
        for path in upload_files(target)
    ]


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", choices=sorted(TARGETS), default="app")
    parser.add_argument("--repo-id", help="default: HF_SPACE_ID (app) / HF_SCENEGEN_SPACE_ID (scenegen)")
    parser.add_argument("--message", help="commit message")
    parser.add_argument("--dry-run", action="store_true", help="print the upload set and the Space README header")
    args = parser.parse_args()

    operations = commit_operations(args.target)
    if args.dry_run:
        size = sum((TARGETS[args.target][0] / op.path_in_repo).stat().st_size for op in operations)
        print(f"Would upload {len(operations)} files ({size / 2**20:.1f} MiB). Space README header:\n")
        print(space_readme(args.target).decode().split("\n---\n", 1)[0] + "\n---")
        return

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    if not args.repo_id:
        if args.target == "app":
            args.repo_id = os.environ.get("HF_SPACE_ID")
        else:
            args.repo_id = os.environ.get("HF_SCENEGEN_SPACE_ID") or f"{api.whoami()['name']}/manga-scenegen"
    if not args.repo_id:
        raise SystemExit("Pass --repo-id or set HF_SPACE_ID")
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

    print(f"Uploading {len(operations)} files to {args.repo_id} ...")
    api.create_commit(
        repo_id=args.repo_id,
        repo_type="space",
        operations=operations,
        commit_message=args.message or f"Deploy {args.target}",
    )
    print(f"Uploaded. Build logs: https://huggingface.co/spaces/{args.repo_id}?logs=build")


if __name__ == "__main__":
    main()
