"""Entrypoint for launching the Colab Gradio app in its Python 3.11 venv."""

from __future__ import annotations

import os

# Colab's Jupyter kernel exports an inline backend that is unavailable inside
# the isolated Python 3.11 venv. Gradio Dataframe imports matplotlib via pandas.
os.environ["MPLBACKEND"] = "Agg"

from colab_app.pipeline import build_app


def env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def main() -> None:
    repo_root = os.environ.get("VIDEOLINGO_REPO_ROOT", "/content/VideoLingo")
    app = build_app(repo_root=repo_root)
    app.queue(default_concurrency_limit=1).launch(
        share=env_flag("GRADIO_SHARE", default=True),
        show_error=True,
        allowed_paths=["/content/workspace"],
    )


if __name__ == "__main__":
    main()
