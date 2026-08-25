import importlib
import os
import unittest
from unittest.mock import patch

import colab_app.launcher as launcher
from colab_app.launcher import env_flag


class LauncherTests(unittest.TestCase):
    def test_launcher_forces_headless_matplotlib_backend(self):
        inherited = "module://matplotlib_inline.backend_inline"
        with patch.dict(os.environ, {"MPLBACKEND": inherited}):
            importlib.reload(launcher)
            self.assertEqual(os.environ["MPLBACKEND"], "Agg")

    def test_env_flag_accepts_colab_boolean_values(self):
        with patch.dict(os.environ, {"GRADIO_SHARE": "true"}):
            self.assertTrue(env_flag("GRADIO_SHARE"))
        with patch.dict(os.environ, {"GRADIO_SHARE": "false"}):
            self.assertFalse(env_flag("GRADIO_SHARE", default=True))

    def test_env_flag_uses_default_when_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertTrue(env_flag("GRADIO_SHARE", default=True))


if __name__ == "__main__":
    unittest.main()
