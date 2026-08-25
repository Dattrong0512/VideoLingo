"""Entrypoint for launching the Colab Gradio app in its Python 3.11 venv."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import zipfile

# Colab's Jupyter kernel exports an inline backend that is unavailable inside
# the isolated Python 3.11 venv. Gradio Dataframe imports matplotlib via pandas.
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("NLTK_DATA", "/content/nltk_data")

from colab_app.pipeline import build_app


NLTK_PACKAGES = {
    "punkt_tab": (
        "tokenizers",
        "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
    ),
    "averaged_perceptron_tagger": (
        "taggers",
        "e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9",
    ),
    "averaged_perceptron_tagger_eng": (
        "taggers",
        "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
    ),
    "cmudict": (
        "corpora",
        "d07cca47fd72ad32ea9d8ad1219f85301eeaf4568f8b6b73747506a71fb5afd6",
    ),
}


def ensure_nltk_data(root: str | Path | None = None) -> Path:
    """Install pinned NLTK resources without disabling NLTK's proxy safeguards."""
    import requests

    root = Path(root or os.environ["NLTK_DATA"])
    root.mkdir(parents=True, exist_ok=True)
    for package, (subdir, expected_sha256) in NLTK_PACKAGES.items():
        target = root / subdir
        if (target / package).exists():
            continue
        url = (
            "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/"
            f"packages/{subdir}/{package}.zip"
        )
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        payload = response.content
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise RuntimeError(f"Checksum NLTK không hợp lệ: {package}")
        target.mkdir(parents=True, exist_ok=True)
        target_root = target.resolve()
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            for member in archive.namelist():
                destination = (target / member).resolve()
                if destination != target_root and target_root not in destination.parents:
                    raise RuntimeError(f"NLTK archive path không an toàn: {member}")
            archive.extractall(target)
    return root


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def main() -> None:
    ensure_nltk_data()
    repo_root = os.environ.get("VIDEOLINGO_REPO_ROOT", "/content/VideoLingo")
    app = build_app(repo_root=repo_root)
    app.queue(default_concurrency_limit=1, status_update_rate=1).launch(
        share=env_flag("GRADIO_SHARE", default=True),
        show_error=True,
        allowed_paths=["/content/workspace"],
    )


if __name__ == "__main__":
    main()
