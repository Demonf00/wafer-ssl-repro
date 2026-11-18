"""Downloader tests require no Kaggle login or network access."""
from pathlib import Path
import runpy
import pytest

ROOT = Path(__file__).resolve().parents[1]
download = runpy.run_path(str(ROOT / "scripts" / "download_dataset.py"))["download"]


class FakeKaggleAPI:
    calls = []

    def authenticate(self):
        self.calls.append("authenticate")

    def dataset_download_files(self, dataset, path, unzip, quiet):
        self.calls.append((dataset, path, unzip, quiet))
        Path(path, "LSWMD.pkl").write_bytes(b"placeholder for test only")


def test_downloader_uses_python_api_not_windows_executable(tmp_path):
    FakeKaggleAPI.calls = []
    result = download(tmp_path / "raw", api_factory=FakeKaggleAPI)
    assert result.is_file()
    assert FakeKaggleAPI.calls[0] == "authenticate"
    assert FakeKaggleAPI.calls[1][0] == "qingyi/wm811k-wafer-map"
    assert FakeKaggleAPI.calls[1][2] is True


def test_existing_pickle_skips_authentication(tmp_path):
    source = tmp_path / "LSWMD.pkl"
    source.write_bytes(b"existing")

    def no_api():
        raise AssertionError("Existing file should not call Kaggle")

    assert download(tmp_path, api_factory=no_api) == source


def test_download_failure_provides_manual_path(tmp_path):
    class UnauthorizedAPI:
        def authenticate(self):
            raise RuntimeError("missing credentials")

    with pytest.raises(SystemExit, match="Kaggle download failed"):
        download(tmp_path, api_factory=UnauthorizedAPI)


def test_missing_file_after_download_is_a_clear_failure(tmp_path):
    class EmptyAPI:
        def authenticate(self):
            pass

        def dataset_download_files(self, *args, **kwargs):
            pass

    with pytest.raises(SystemExit, match="not found"):
        download(tmp_path, api_factory=EmptyAPI)


def test_nested_dataset_file_is_relocated(tmp_path):
    class NestedAPI:
        def authenticate(self):
            pass

        def dataset_download_files(self, dataset, path, unzip, quiet):
            folder = Path(path) / "extract"
            folder.mkdir(parents=True)
            (folder / "LSWMD.pkl").write_bytes(b"nested-test")

    assert download(tmp_path, api_factory=NestedAPI) == tmp_path / "LSWMD.pkl"


def test_preprocessor_reports_missing_dataset_before_pickle(tmp_path):
    """A missing download should not be diagnosed as a pandas-version error."""
    import subprocess
    import sys

    missing = tmp_path / "does-not-exist.pkl"
    result = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "prepare_wm811k.py"),
        "--input", str(missing), "--out", str(tmp_path / "processed"),
    ], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert "Missing WM-811K source file:" in (result.stdout + result.stderr)
    assert "legacy pandas pickle" not in (result.stdout + result.stderr)
