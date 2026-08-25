import ast
import tempfile
import unittest
from pathlib import Path

from colab_app.pipeline import (
    PipelineConfig,
    Rect,
    ass_timestamp,
    boxes_from_annotation,
    build_blur_filter,
    dependency_hashes,
    extract_douyin_video_id,
    stable_hash,
    write_ass,
)


def config(**changes):
    values = dict(
        video_id="7341234567890123456",
        source_url="https://www.douyin.com/video/7341234567890123456",
        source_sha256="source-hash",
        width=1080,
        height=1920,
        duration=60.0,
        range_start=10.0,
        range_end=30.0,
        subtitle_region=Rect(60, 1450, 960, 360),
        voice_mapping={"SPEAKER_00": "VanSon", "SPEAKER_01": "Linh"},
        voice_hashes={"VanSon": "low", "Linh": "high"},
    )
    values.update(changes)
    return PipelineConfig(**values)


class DouyinTests(unittest.TestCase):
    def test_extracts_normal_and_query_ids(self):
        expected = "7341234567890123456"
        self.assertEqual(extract_douyin_video_id(f"https://www.douyin.com/video/{expected}"), expected)
        self.assertEqual(extract_douyin_video_id(f"https://www.douyin.com/?modal_id={expected}"), expected)

    def test_short_link_needs_resolution(self):
        self.assertIsNone(extract_douyin_video_id("https://v.douyin.com/AbCdEf/"))


class CacheTests(unittest.TestCase):
    def test_hidden_processing_defaults(self):
        default_config = config()
        self.assertEqual(default_config.blur_strength, 25)
        source = (Path(__file__).resolve().parents[1] / "colab_app/pipeline.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        assignments = {
            node.targets[0].id: node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"blur_strength", "use_demucs"}
            and isinstance(node.value, ast.Call)
        }
        for name in ("blur_strength", "use_demucs"):
            keywords = {item.arg: item.value for item in assignments[name].keywords}
            self.assertIsInstance(keywords["visible"], ast.Constant)
            self.assertFalse(keywords["visible"].value)

    def test_stable_hash_ignores_dict_order(self):
        self.assertEqual(stable_hash({"a": 1, "b": 2}), stable_hash({"b": 2, "a": 1}))

    def test_geometry_only_invalidates_render(self):
        before = dependency_hashes(config())
        after = dependency_hashes(config(blur_regions=[Rect(1, 2, 100, 90)]))
        for stage in ("download", "transcript", "diarization", "gemini", "tts", "mix"):
            self.assertEqual(before[stage], after[stage], stage)
        self.assertNotEqual(before["render"], after["render"])

    def test_voice_change_invalidates_tts_and_downstream(self):
        before = dependency_hashes(config())
        after = dependency_hashes(config(voice_mapping={"SPEAKER_00": "Linh", "SPEAKER_01": "Linh"}))
        for stage in ("download", "transcript", "diarization", "gemini"):
            self.assertEqual(before[stage], after[stage], stage)
        for stage in ("tts", "mix", "render"):
            self.assertNotEqual(before[stage], after[stage], stage)

    def test_gemini_model_invalidates_gemini_and_downstream(self):
        before = dependency_hashes(config())
        after = dependency_hashes(config(gemini_model="gemini-other"))
        for stage in ("download", "transcript", "diarization"):
            self.assertEqual(before[stage], after[stage], stage)
        for stage in ("gemini", "tts", "mix", "render"):
            self.assertNotEqual(before[stage], after[stage], stage)


class GeometryTests(unittest.TestCase):
    def test_annotation_coordinates_are_clamped_to_original(self):
        annotation = {"boxes": [{"xmin": 1000, "ymin": 1800, "xmax": 1200, "ymax": 2100}]}
        self.assertEqual(boxes_from_annotation(annotation, 1080, 1920), [Rect(1000, 1800, 80, 120)])

    def test_blur_filter_contains_crop_overlay_and_time(self):
        expression, label = build_blur_filter([Rect(10, 20, 100, 80, 3, 8)], 14)
        self.assertIn("crop=100:80:10:20", expression)
        self.assertIn("boxblur=luma_radius=14", expression)
        self.assertIn("between(t,3.000,8.000)", expression)
        self.assertEqual(label, "vblur0")

    def test_ass_is_positioned_and_clipped(self):
        segments = [{"start": 11.0, "end": 13.0, "speaker": "SPEAKER_00", "vi": "Xin chào các bạn."}]
        with tempfile.TemporaryDirectory() as directory:
            path = write_ass(segments, config(), Path(directory) / "test.ass", offset=10, clip_duration=5)
            text = path.read_text(encoding="utf-8-sig")
        self.assertIn(r"\pos(540,1792)", text)
        self.assertIn(r"\clip(60,1450,1020,1810)", text)
        self.assertIn("0:00:01.00,0:00:03.00", text)

    def test_ass_timestamp_rollover(self):
        self.assertEqual(ass_timestamp(3661.25), "1:01:01.25")


if __name__ == "__main__":
    unittest.main()
