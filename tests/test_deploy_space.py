import yaml

from main.scripts.deploy_space import (
    PROJECT_ROOT,
    README,
    SPACE_METADATA,
    commit_operations,
    space_readme,
    upload_files,
)


def test_readme_in_git_has_no_space_header():
    # The Space header is added at deploy time so GitHub shows a clean README.
    assert not README.read_text(encoding="utf-8").startswith("---")


def test_space_readme_puts_metadata_on_top_of_the_readme():
    text = space_readme().decode()
    assert text.startswith("---\n")
    header, body = text[4:].split("\n---\n", 1)
    assert yaml.safe_load(header) == SPACE_METADATA
    assert SPACE_METADATA["sdk"] == "gradio" and SPACE_METADATA["sdk_version"]
    assert (PROJECT_ROOT / SPACE_METADATA["app_file"]).is_file()
    assert body.strip() == README.read_text(encoding="utf-8").strip()


def test_upload_set_has_the_app_and_nothing_private():
    files = upload_files()
    assert {"README.md", "requirements.txt", "main/app.py"} <= set(files)
    for path in files:
        assert path in ("README.md", "requirements.txt") or path.startswith("main/")
        assert "__pycache__" not in path and not path.endswith(".pyc") and not path.startswith(".env")


def test_readme_operation_carries_the_header():
    ops = {op.path_in_repo: op for op in commit_operations()}
    assert ops["README.md"].path_or_fileobj == space_readme()


def test_files_removed_locally_are_deleted_from_the_space():
    remote = ["README.md", "main/app.py", "main/gone.py", ".gitattributes", "notes.txt"]
    deletes = [op.path_in_repo for op in commit_operations(remote) if not hasattr(op, "path_or_fileobj")]
    # Only files under the deployed paths are removed; the Hub's own files stay.
    assert deletes == ["main/gone.py"]
