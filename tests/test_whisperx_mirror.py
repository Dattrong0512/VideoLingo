import ast
import os
import subprocess
import time
import unittest
from pathlib import Path
from types import SimpleNamespace


SOURCE = Path(__file__).resolve().parents[1] / "core/asr_backend/whisperX_local.py"


def load_check_hf_mirror(run):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "check_hf_mirror"
    )
    function.decorator_list = []
    namespace = {
        "os": os,
        "subprocess": SimpleNamespace(run=run),
        "time": time,
        "rprint": lambda *_args, **_kwargs: None,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["check_hf_mirror"]


class HuggingFaceMirrorTests(unittest.TestCase):
    def test_auto_detected_chinese_does_not_force_a_second_asr_pass(self):
        source = SOURCE.read_text(encoding="utf-8")
        self.assertNotIn("Please specify the transcription language as zh and try again!", source)

    def test_missing_ping_uses_official_huggingface_endpoint(self):
        def missing_ping(*_args, **_kwargs):
            raise FileNotFoundError(2, "No such file or directory", "ping")

        check_hf_mirror = load_check_hf_mirror(missing_ping)
        self.assertEqual(check_hf_mirror(), "https://huggingface.co")


if __name__ == "__main__":
    unittest.main()
