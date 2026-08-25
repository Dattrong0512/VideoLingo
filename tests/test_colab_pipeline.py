import ast
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from colab_app.pipeline import (
    DEFAULT_VOICE_MODEL,
    PipelineConfig,
    Rect,
    _wrap_subtitle,
    _cookie_expiry,
    ass_timestamp,
    boxes_from_annotation,
    build_blur_filter,
    dependency_hashes,
    extract_douyin_video_id,
    generate_tts_segments,
    infer_subtitle_rect,
    labeled_regions_from_annotation,
    pipeline_config_from_dict,
    prepare_persistent_cookie,
    regions_for_render,
    stable_hash,
    voice_mapping_from_table,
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
    def test_fast_vietnamese_voice_model_is_default(self):
        self.assertEqual(DEFAULT_VOICE_MODEL, "g-group-ai-lab/gwen-tts-0.6B")

    def test_ui_offers_auto_manual_single_canvas_workflow(self):
        default_config = config()
        self.assertEqual(default_config.blur_strength, 25)
        source = (Path(__file__).resolve().parents[1] / "colab_app/pipeline.py").read_text(encoding="utf-8")
        ast.parse(source)
        self.assertIn('choices=["Tự động", "Thủ công"]', source)
        self.assertEqual(source.count("image_annotator("), 1)
        self.assertIn('label_list=["Blur", "Subtitle"]', source)
        self.assertNotIn("blur_strength = gr.Slider", source)
        self.assertNotIn("use_demucs = gr.Checkbox", source)

    def test_auto_mode_does_not_discard_extra_blur_boxes(self):
        annotation = {"boxes": [
            {"xmin": 10, "ymin": 20, "xmax": 110, "ymax": 80, "label": "Blur"},
            {"xmin": 200, "ymin": 30, "xmax": 320, "ymax": 95, "label": "Blur"},
            {"xmin": 40, "ymin": 700, "xmax": 1040, "ymax": 900, "label": "Subtitle"},
        ]}
        blurs, subtitle = regions_for_render(
            annotation, 1080, 1920, "Tự động", Rect(30, 650, 1020, 170),
        )
        self.assertEqual(len(blurs), 3)
        self.assertIn(Rect(10, 20, 100, 60), blurs)
        self.assertIn(Rect(200, 30, 120, 65), blurs)
        self.assertEqual(subtitle, Rect(40, 700, 1000, 200))

    def test_voice_clone_uses_icl_reference_transcript(self):
        source = (Path(__file__).resolve().parents[1] / "colab_app/pipeline.py").read_text(encoding="utf-8")
        self.assertIn("x_vector_only_mode=False", source)
        self.assertIn("reference_texts", source)

    def test_new_icl_backend_invalidates_old_tts_cache(self):
        self.assertEqual(config().tts_backend, "gwen-tts-0.6b-icl-v3-voiced-ref")

    def test_user_can_override_each_speaker_voice(self):
        table = [
            ["ignored editable name", 215.0, "Linh"],
            ["also ignored", 118.0, "VanSon"],
        ]
        self.assertEqual(
            voice_mapping_from_table(table, ["SPEAKER_00", "SPEAKER_01"]),
            {"SPEAKER_00": "Linh", "SPEAKER_01": "VanSon"},
        )

    @unittest.skipUnless(importlib.util.find_spec("pydub"), "pydub is required")
    def test_one_clone_failure_does_not_force_later_segments_to_edge(self):
        class Backend:
            def __init__(self):
                self.calls = 0

            def synthesize(self, text, reference, reference_text, destination):
                from pydub import AudioSegment
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("first segment failed")
                AudioSegment.silent(duration=200).export(destination, format="wav")

        def fallback(text, voice, destination):
            from pydub import AudioSegment
            AudioSegment.silent(duration=200).export(destination, format="wav")
            return Path(destination)

        backend = Backend()
        segments = {"segments": [
            {"id": 0, "start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "vi": "Một"},
            {"id": 1, "start": 1.0, "end": 2.0, "speaker": "SPEAKER_00", "vi": "Hai"},
        ]}
        with tempfile.TemporaryDirectory() as directory, mock.patch(
            "colab_app.pipeline.edge_tts_fallback", side_effect=fallback,
        ):
            results, fallbacks = generate_tts_segments(
                segments, config(voice_mapping={"SPEAKER_00": "VanSon"}), directory,
                {"VanSon": Path(directory) / "reference.wav"}, backend,
                reference_texts={"VanSon": "Giọng tham chiếu"},
            )
        self.assertEqual(backend.calls, 2)
        self.assertEqual(fallbacks, ["0"])
        self.assertFalse(results[1]["fallback"])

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
    def test_one_labeled_canvas_supports_many_blurs_and_one_subtitle(self):
        annotation = {"boxes": [
            {"xmin": 10, "ymin": 20, "xmax": 210, "ymax": 90, "label": "Blur"},
            {"xmin": 300, "ymin": 30, "xmax": 500, "ymax": 100, "label": "Blur"},
            {"xmin": 50, "ymin": 700, "xmax": 1030, "ymax": 930, "label": "Subtitle"},
        ]}
        blurs, subtitle = labeled_regions_from_annotation(annotation, 1080, 1920)
        self.assertEqual(len(blurs), 2)
        self.assertEqual(subtitle, Rect(50, 700, 980, 230))

    def test_manual_canvas_requires_exactly_one_subtitle(self):
        with self.assertRaisesRegex(ValueError, "đúng một vùng Subtitle"):
            labeled_regions_from_annotation({"boxes": []}, 1080, 1920)

    def test_pipeline_config_round_trip_restores_rectangles(self):
        original = config(blur_regions=[Rect(10, 20, 300, 100, 0, 60)])
        restored = pipeline_config_from_dict(original.as_dict())
        self.assertEqual(restored.blur_regions, original.blur_regions)
        self.assertEqual(restored.subtitle_region, original.subtitle_region)

    def test_auto_subtitle_region_prefers_repeated_lower_text_band(self):
        candidates = []
        for frame in range(10):
            candidates.append((frame, Rect(180, 1430 + frame % 3, 720, 70)))
            candidates.append((frame, Rect(850, 300 + frame * 20, 140, 40)))
        rect, confidence = infer_subtitle_rect(candidates, 1080, 1920)
        self.assertGreaterEqual(confidence, 0.9)
        self.assertLess(rect.y, 1430)
        self.assertGreater(rect.width, 720)
        self.assertLess(rect.height, 400)

    def test_auto_subtitle_region_has_safe_fallback(self):
        rect, confidence = infer_subtitle_rect([], 1080, 1920)
        self.assertEqual(confidence, 0)
        self.assertGreater(rect.y, 1200)
        self.assertGreater(rect.width, 900)

    def test_annotation_coordinates_are_clamped_to_original(self):
        annotation = {"boxes": [{"xmin": 1000, "ymin": 1800, "xmax": 1200, "ymax": 2100}]}
        self.assertEqual(boxes_from_annotation(annotation, 1080, 1920), [Rect(1000, 1800, 80, 120)])

    def test_blur_filter_contains_crop_overlay_and_time(self):
        expression, label = build_blur_filter([Rect(10, 20, 100, 80, 3, 8)], 14)
        self.assertIn("crop=100:80:10:20", expression)
        self.assertIn("boxblur=luma_radius=14", expression)
        self.assertIn("between(t,3.000,8.000)", expression)
        self.assertEqual(label, "vblur0")

    def test_short_blur_region_clamps_chroma_radius_for_ffmpeg(self):
        expression, _ = build_blur_filter([Rect(122, 891, 510, 75)], 25)
        self.assertIn("luma_radius=25", expression)
        self.assertIn("chroma_radius=12", expression)

    def test_ass_is_positioned_and_clipped(self):
        segments = [{"start": 11.0, "end": 13.0, "speaker": "SPEAKER_00", "vi": "Xin chào các bạn."}]
        with tempfile.TemporaryDirectory() as directory:
            path = write_ass(segments, config(), Path(directory) / "test.ass", offset=10, clip_duration=5)
            text = path.read_text(encoding="utf-8-sig")
        self.assertIn(r"\pos(540,1792)", text)
        self.assertIn(r"\clip(60,1450,1020,1810)", text)
        self.assertIn("0:00:01.00,0:00:03.00", text)
        self.assertNotIn("&H78000000", text)
        self.assertIn(",1,3,0,2,0,0,0,1", text)
        self.assertIn("Style: Vietnamese,Noto Sans", text)

    def test_subtitle_wrapping_never_discards_dialogue(self):
        source = "một hai ba bốn năm sáu bảy tám chín mười"
        wrapped = _wrap_subtitle(source, 7)
        self.assertIn("mười", wrapped)

    def test_ass_timestamp_rollover(self):
        self.assertEqual(ass_timestamp(3661.25), "1:01:01.25")


class CookieTests(unittest.TestCase):
    class FakeDrive:
        folder_ids = {"root": "root-folder"}

        def __init__(self):
            self.uploads = []

        def ensure_folder(self, parent, name):
            self.created = (parent, name)
            return "config-folder"

        def upload_relative(self, parent, local, relative, mime):
            self.uploads.append((parent, Path(local).name, relative, mime))

        def download_relative(self, parent, relative, destination):
            return False

    def test_netscape_douyin_cookie_expiry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.txt"
            path.write_text(
                "# Netscape HTTP Cookie File\n"
                "#HttpOnly_.douyin.com\tTRUE\t/\tTRUE\t4102444800\tsessionid\tsecret\n",
                encoding="utf-8",
            )
            expired, rows = _cookie_expiry(path, now=2_000_000_000)
        self.assertFalse(expired)
        self.assertEqual(rows, 1)

    def test_uploaded_cookie_is_persisted_in_drive_config(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "upload.txt"
            cache = Path(directory) / "cache" / "douyin_cookies.txt"
            source.write_text(
                ".douyin.com\tTRUE\t/\tTRUE\t4102444800\tsessionid\tsecret\n",
                encoding="utf-8",
            )
            drive = self.FakeDrive()
            path, note = prepare_persistent_cookie(drive, str(source), cache)
        self.assertEqual(path, str(cache))
        self.assertIn("Google Drive", note)
        self.assertEqual(drive.created, ("root-folder", "Config"))
        self.assertEqual(drive.uploads[0][2], "douyin_cookies.txt")

    def test_rejects_non_douyin_cookie_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cookies.txt"
            path.write_text("example.com\tTRUE\t/\tTRUE\t0\ta\tb\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Douyin"):
                _cookie_expiry(path)


if __name__ == "__main__":
    unittest.main()
