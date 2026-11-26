"""Create (if needed) the app's ZeroGPU Gradio Space and upload the code to it.

Uploads README.md, requirements.txt and main/. Test pages, outputs, .env and caches never
leave the machine.

The Space's YAML header (title, sdk, sdk_version, app_file, ...) is not kept in README.md,
so GitHub shows a clean README. It lives in SPACE_METADATA below and is put on top of the
README only in the copy sent to the Space. Everything goes up in a single commit (one rebuild),
which also deletes Space files under those paths that no longer exist locally.

Usage:
    uv run python -m main.scripts.deploy_space --message "..."   # HF_SPACE_ID from .env
    uv run python -m main.scripts.deploy_space --dry-run         # show what would be uploaded
"""

from __future__ import annotations

import argparse
import os
from importlib.metadata import version
from pathlib import Path

import yaml
from dotenv import load_dotenv
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.utils import filter_repo_objects

PROJECT_ROOT = Path(__file__).resolve().parents[2]
README = PROJECT_ROOT / "README.md"
ALLOW = ["README.md", "requirements.txt", "main/**"]
IGNORE = ["**/__pycache__/**", "**/*.pyc", "main/weights/**", ".env", ".env.*"]
ZERO_GPU_HARDWARE = "zero-a10g"  # Hub's flavor id for ZeroGPU, whatever GPU currently backs it

# Space configuration (https://huggingface.co/docs/hub/spaces-config-reference). The Gradio
# version follows the local pin in pyproject.toml, so the Space runs what tests ran against.
SPACE_METADATA = {
    "title": "Manga Colorizer",
    "emoji": "🎨",
    "colorFrom": "indigo",
    "colorTo": "pink",
    "sdk": "gradio",
    "sdk_version": version("gradio"),
    "python_version": "3.12",
    "app_file": "main/app.py",
    "pinned": False,
}


def space_readme() -> bytes:
    """README.md with the Space's YAML header on top."""
    body = README.read_text(encoding="utf-8")
    if body.startswith("---\n"):
        raise SystemExit("README.md has its own YAML header; move it into SPACE_METADATA instead.")
    header = yaml.safe_dump(SPACE_METADATA, sort_keys=False, allow_unicode=True)
    return f"---\n{header}---\n\n{body}".encode()


def upload_files() -> list[str]:
    """Paths (relative to the project root, POSIX style) that go to the Space."""
    paths = sorted(p.relative_to(PROJECT_ROOT).as_posix() for p in PROJECT_ROOT.glob("main/**/*") if p.is_file())
    return list(
        filter_repo_objects(["README.md", "requirements.txt", *paths], allow_patterns=ALLOW, ignore_patterns=IGNORE)
    )


def commit_operations(remote_files: list[str] = ()) -> list[CommitOperationAdd | CommitOperationDelete]:
    """Add every local file; delete Space files under our paths that no longer exist locally."""
    local = upload_files()
    adds = [CommitOperationAdd(path, space_readme() if path == "README.md" else PROJECT_ROOT / path) for path in local]
    stale = set(filter_repo_objects(remote_files, allow_patterns=ALLOW)) - set(local)
    return adds + [CommitOperationDelete(path) for path in sorted(stale)]


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", help="default: HF_SPACE_ID")
    parser.add_argument("--message", help="commit message")
    parser.add_argument("--dry-run", action="store_true", help="print the upload set and the Space README header")
    args = parser.parse_args()

    repo_id = args.repo_id or os.environ.get("HF_SPACE_ID")
    if not repo_id:
        raise SystemExit("Pass --repo-id or set HF_SPACE_ID")
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    exists = api.repo_exists(repo_id, repo_type="space")
    operations = commit_operations(api.list_repo_files(repo_id, repo_type="space") if exists else [])
    adds = [op for op in operations if isinstance(op, CommitOperationAdd)]
    deletes = [op.path_in_repo for op in operations if isinstance(op, CommitOperationDelete)]
    if args.dry_run:
        size = sum((PROJECT_ROOT / op.path_in_repo).stat().st_size for op in adds)
        print(f"Would upload {len(adds)} files ({size / 2**20:.1f} MiB) to {repo_id}.")
        print(f"Would delete {len(deletes)} files no longer in the repo: {deletes}")
        print("Space README header:\n" + space_readme().decode().split("\n---\n", 1)[0] + "\n---")
        return

    if not exists:
        api.create_repo(repo_id, repo_type="space", space_sdk="gradio", space_hardware=ZERO_GPU_HARDWARE, private=True)
        print(f"Created private ZeroGPU Space {repo_id}")
    elif not api.space_info(repo_id).private:
        # The app is public on purpose: every page and API is behind APP_PASSWORD (main/auth.py).
        print(f"Note: {repo_id} is public; make sure the APP_PASSWORD secret is set.")

    print(f"Uploading {len(adds)} files and deleting {len(deletes)} stale ones on {repo_id} ...")
    api.create_commit(
        repo_id=repo_id,
        repo_type="space",
        operations=operations,
        commit_message=args.message or "Deploy app",
    )
    print(f"Uploaded. Build logs: https://huggingface.co/spaces/{repo_id}?logs=build")


if __name__ == "__main__":
    main()
