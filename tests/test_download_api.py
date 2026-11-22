import importlib.util
from pathlib import Path
import subprocess

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "download_api.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location("download_api", SCRIPT_PATH)
assert SCRIPT_SPEC is not None and SCRIPT_SPEC.loader is not None
download_api = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(download_api)


def test_download_promotes_only_complete_partial(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "D4" / "X_train.mat"

    def fake_run(command, check):
        assert check is True
        assert "--fail" in command
        partial = Path(command[command.index("--output") + 1])
        assert partial.name == "X_train.mat.part"
        partial.write_bytes(b"complete")

    monkeypatch.setattr(download_api.subprocess, "run", fake_run)
    download_api.download_file(["GET", "https://example.test/file"], destination, 8)
    assert destination.read_bytes() == b"complete"
    assert not destination.with_suffix(".mat.part").exists()


def test_incomplete_download_keeps_existing_destination(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "X_train.mat"
    destination.write_bytes(b"previous")

    def fake_run(command, check):
        Path(command[command.index("--output") + 1]).write_bytes(b"short")

    monkeypatch.setattr(download_api.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="文件大小不符"):
        download_api.download_file(["GET", "https://example.test/file"], destination, 8)
    assert destination.read_bytes() == b"previous"
    assert destination.with_suffix(".mat.part").read_bytes() == b"short"


def test_failed_curl_does_not_expose_signed_url_or_headers(tmp_path: Path, monkeypatch) -> None:
    def fake_run(command, check):
        raise subprocess.CalledProcessError(22, command)

    monkeypatch.setattr(download_api.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError) as captured:
        download_api.download_file(
            ["GET", "https://example.test/file?signature=SECRET", "Authorization: SECRET"],
            tmp_path / "X_train.mat", 8,
        )
    assert "SECRET" not in str(captured.value)
    assert "22" in str(captured.value)


def test_complete_partial_is_promoted_without_redownload(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "X_train.mat"
    destination.with_suffix(".mat.part").write_bytes(b"complete")

    def unexpected_run(*args, **kwargs):
        pytest.fail("complete partial file must not be downloaded again")

    monkeypatch.setattr(download_api.subprocess, "run", unexpected_run)
    download_api.download_file(["GET", "https://example.test/file"], destination, 8)
    assert destination.read_bytes() == b"complete"


def test_dotenv_keeps_existing_environment(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / ".env"
    path.write_text('ANYSHARE_TOKEN="from-file"\n# ignored\n', encoding="utf-8")
    monkeypatch.setenv("ANYSHARE_TOKEN", "from-environment")
    download_api._load_dotenv(path)
    assert download_api.os.environ["ANYSHARE_TOKEN"] == "from-environment"


def test_list_only_does_not_request_download_urls(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ANYSHARE_TOKEN", "test-token")
    monkeypatch.setattr(download_api, "_load_dotenv", lambda path: None)

    def fake_list_folder(folder_id, token):
        if folder_id == download_api.ROOT:
            return {"dirs": [{"name": "D4", "id": "d4-folder"}]}
        return {"files": [{"name": "X_train.mat", "size": 8}]}

    monkeypatch.setattr(download_api, "list_folder", fake_list_folder)
    status = download_api.main([
        "--datasets", "D4", "--files", "X_train.mat", "--list-only",
        "--output", str(tmp_path / "data"),
    ])
    assert status == 0
    assert not (tmp_path / "data").exists()


def test_missing_remote_files_return_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ANYSHARE_TOKEN", "test-token")
    monkeypatch.setattr(download_api, "_load_dotenv", lambda path: None)

    def fake_list_folder(folder_id, token):
        if folder_id == download_api.ROOT:
            return {"dirs": [{"name": "D4", "id": "d4-folder"}]}
        return {"files": []}

    monkeypatch.setattr(download_api, "list_folder", fake_list_folder)
    assert download_api.main([
        "--datasets", "D4", "--files", "X_train.mat", "--output", str(tmp_path)
    ]) == 1
