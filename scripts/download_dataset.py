"""Download the official WM-811K dataset using Kaggle's Python API.

Avoids invoking the Windows kaggle.exe console-script launcher (which may fail
with "Failed to canonicalize script path" in uv-managed virtual environments).

Authentication follows Kaggle's documented credential methods (for example,
a Kaggle API token or ~/.kaggle/kaggle.json). Never check tokens into Git.
"""
import argparse
from pathlib import Path
import shutil

DATASET = "qingyi/wm811k-wafer-map"
URL = "https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map"


def download(out: Path, api_factory=None) -> Path:
    """Download and extract WM-811K, or reuse an existing LSWMD.pkl.

    api_factory is injected by unit tests; normally KaggleApi is imported from
    the installed kaggle package. No shell commands or console scripts are used.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    expected = out / "LSWMD.pkl"
    if expected.is_file():
        print("Dataset already present:", expected)
        return expected

    if api_factory is None:
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
        except (ImportError, OSError) as exc:
            raise SystemExit(
                "Kaggle Python package is missing or could not be imported. "
                "Install it in your active environment with "
                "'uv pip install -e \".[notebook,download]\"'. "
                f"Or download LSWMD.pkl manually from {URL}."
            ) from exc
        api_factory = KaggleApi

    try:
        api = api_factory()
        api.authenticate()
        print("Downloading from", URL, flush=True)
        api.dataset_download_files(DATASET, path=str(out), unzip=True, quiet=False)
    except Exception as exc:
        raise SystemExit(
            "Kaggle download failed. Check Kaggle API credentials, internet "
            "connection and free disk space. You can also manually download "
            f"LSWMD.pkl from {URL} and put it at {expected}. "
            f"Original error: {exc}"
        ) from exc

    if not expected.is_file():
        # The Kaggle archive normally extracts at the root, but allow a
        # nested archive layout without accepting similarly named files.
        candidates = [p for p in out.rglob("LSWMD.pkl") if p.is_file()]
        if len(candidates) == 1:
            shutil.move(str(candidates[0]), str(expected))
        else:
            raise SystemExit(
                f"Download finished but {expected} was not found. "
                f"Matching files in the download directory: {candidates}. "
                "Inspect the dataset archive; do not run preprocessing yet."
            )
    print("Saved:", expected, f"({expected.stat().st_size / 1024**3:.2f} GiB)")
    return expected


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/raw",
                        help="Directory that will contain LSWMD.pkl")
    args = parser.parse_args(argv)
    download(Path(args.out))


if __name__ == "__main__":
    main()
