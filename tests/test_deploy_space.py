import yaml

from main.scripts.deploy_space import (
    PROJECT_ROOT,
    SPACE_METADATA,
    TARGETS,
    commit_operations,
    space_readme,
    upload_files,
)


def _split(readme: bytes) -> tuple[dict, str]:
    text = readme.decode()
    assert text.startswith("---\n")
    header, body = text[4:].split("\n---\n", 1)
    return yaml.safe_load(header), body


def test_readmes_in_git_have_no_space_header():
    # The Space header is added at deploy time so GitHub shows a clean README.
    for folder, _ in TARGETS.values():
        assert not (folder / "README.md").read_text(encoding="utf-8").startswith("---")


def test_space_readme_puts_metadata_on_top_of_the_readme():
    for target in TARGETS:
        header, body = _split(space_readme(target))
        assert header == SPACE_METADATA[target]
        assert header["sdk"] == "gradio" and header["sdk_version"] and header["app_file"]
        assert body.strip() == (TARGETS[target][0] / "README.md").read_text(encoding="utf-8").strip()
    assert (PROJECT_ROOT / SPACE_METADATA["app"]["app_file"]).is_file()


def test_upload_set_has_the_app_and_nothing_private():
    files = upload_files("app")
    assert {"README.md", "requirements.txt", "main/app.py"} <= set(files)
    for path in files:
        assert path in ("README.md", "requirements.txt") or path.startswith("main/")
        assert "__pycache__" not in path and not path.endswith(".pyc") and not path.startswith(".env")
    assert set(upload_files("scenegen")) == {"README.md", "requirements.txt", "app.py"}


def test_readme_operation_carries_the_header():
    ops = {op.path_in_repo: op for op in commit_operations("app")}
    assert ops["README.md"].path_or_fileobj == space_readme("app")
