import importlib.util
import unittest
from pathlib import Path


HAS_UI = bool(importlib.util.find_spec("gradio") and importlib.util.find_spec("gradio_image_annotation"))


class FakeDrive:
    folder_ids = {"root": "fake-root", "output": "fake-output", "voice": "fake-voice"}

    def list_folders(self, _parent_id):
        return []


@unittest.skipUnless(HAS_UI, "Gradio UI dependencies are required")
class ColabUiSmokeTests(unittest.TestCase):
    def test_build_app_with_pinned_gradio_versions(self):
        import gradio as gr

        from colab_app.pipeline import build_app

        app = build_app(drive=FakeDrive(), repo_root=Path(__file__).resolve().parents[1])
        self.assertIsInstance(app, gr.Blocks)


if __name__ == "__main__":
    unittest.main()
