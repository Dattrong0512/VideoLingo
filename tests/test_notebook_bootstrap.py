import ast
import json
import unittest
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "Douyin_VideoLingo_Colab.ipynb"


def load_code_cell_source(marker):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
        and any(marker in line for line in cell.get("source", []))
    )


def load_bootstrap_source():
    return load_code_cell_source("FORK_REPOSITORY_URL")


def load_clean_colab_param():
    bootstrap = load_bootstrap_source()
    tree = ast.parse(bootstrap)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_clean_colab_param"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {}
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    return namespace["_clean_colab_param"]


class NotebookBootstrapTests(unittest.TestCase):
    def test_missing_gpu_has_actionable_runtime_error(self):
        bootstrap = load_bootstrap_source()
        self.assertIn('if shutil.which("nvidia-smi") is None:', bootstrap)
        self.assertIn("Runtime → Change runtime type → T4 GPU", bootstrap)
        self.assertLess(
            bootstrap.index('if shutil.which("nvidia-smi") is None:'),
            bootstrap.index('subprocess.run(["nvidia-smi"]'),
        )

    def test_gradio_launcher_streams_inner_process_traceback(self):
        launcher = load_code_cell_source("# @title 3. Chạy Gradio")
        self.assertIn("subprocess.Popen", launcher)
        self.assertIn("stderr=subprocess.STDOUT", launcher)
        self.assertIn("for line in process.stdout", launcher)
        self.assertIn('"-m", "colab_app.launcher"', launcher)
        self.assertNotIn('"-c", launcher', launcher)
        self.assertIn('"MPLBACKEND": "Agg"', launcher)
        self.assertIn('"GRADIO_HEARTBEAT_INTERVAL": "5"', launcher)

    def test_gradio_launcher_is_self_contained_after_colab_reconnect(self):
        launcher = load_code_cell_source("# @title 3. Chạy Gradio")
        self.assertIn("import os, pathlib, subprocess", launcher)
        self.assertIn("from google.colab import auth, userdata", launcher)
        self.assertIn('REPO = pathlib.Path("/content/VideoLingo")', launcher)
        self.assertIn('PY = "/content/videolingo-venv/bin/python"', launcher)
        self.assertIn("auth.authenticate_user()", launcher)
        self.assertIn("Hãy chạy Cell 1 trước", launcher)

    def test_manual_single_canvas_installs_compatible_annotation_component(self):
        bootstrap = load_bootstrap_source()
        self.assertIn('"gradio==5.50.0"', bootstrap)
        self.assertIn('"gradio_image_annotation==0.4.1"', bootstrap)

    def test_uv_environment_is_seeded_before_python_m_pip(self):
        tree = ast.parse(load_bootstrap_source())
        uv_venv_call = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "run"
            and isinstance(node.args[0], ast.List)
            and len(node.args[0].elts) >= 2
            and all(isinstance(item, ast.Constant) for item in node.args[0].elts[:2])
            and [item.value for item in node.args[0].elts[:2]] == ["uv", "venv"]
        )
        arguments = [item.value for item in uv_venv_call.args[0].elts if isinstance(item, ast.Constant)]
        self.assertIn("--seed", arguments)

    def test_colab_does_not_need_ping_after_mirror_fallback_fix(self):
        self.assertNotIn("iputils-ping", load_bootstrap_source())

    def test_reuses_repo_and_installed_dependencies_in_same_runtime(self):
        bootstrap = load_bootstrap_source()
        self.assertIn('"pull", "--ff-only"', bootstrap)
        self.assertIn("dependency_marker", bootstrap)
        self.assertNotIn("shutil.rmtree(REPO)", bootstrap)

    def test_colab_preloads_nltk_data_without_relaxing_proxy_security(self):
        bootstrap = load_bootstrap_source()
        self.assertIn("ensure_nltk_data", bootstrap)
        self.assertNotIn("NLTK_ALLOW_PROXIED_URLOPEN", bootstrap)
        launcher_module = (
            NOTEBOOK.parent / "colab_app/launcher.py"
        ).read_text(encoding="utf-8")
        for package in ("punkt_tab", "averaged_perceptron_tagger", "cmudict"):
            self.assertIn(package, launcher_module)
        launcher = load_code_cell_source("# @title 3. Chạy Gradio")
        self.assertIn('"NLTK_DATA": "/content/nltk_data"', launcher)

    def test_removes_quotes_accidentally_pasted_into_colab_fields(self):
        clean = load_clean_colab_param()
        self.assertEqual(
            clean('"https://github.com/Dattrong0512/VideoLingo.git"'),
            "https://github.com/Dattrong0512/VideoLingo.git",
        )
        self.assertEqual(
            clean('"feature/douyin-colab-gradio"'),
            "feature/douyin-colab-gradio",
        )

    def test_preserves_normal_values_and_trims_whitespace(self):
        clean = load_clean_colab_param()
        self.assertEqual(clean("  feature/douyin-colab-gradio  "), "feature/douyin-colab-gradio")


if __name__ == "__main__":
    unittest.main()
