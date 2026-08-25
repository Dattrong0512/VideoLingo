import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from colab_app.pipeline import PipelineConfig, Rect, ffprobe, render_video


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg is required")
class RenderSmokeTests(unittest.TestCase):
    def test_real_ffmpeg_blur_ass_audio_render(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "input").mkdir()
            (root / "output/audio").mkdir(parents=True)
            source = root / "input/source.mp4"
            audio = root / "output/audio/full_mix.wav"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=24",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                    "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(source),
                ],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(source), "-vn", "-ac", "2", "-ar", "48000", str(audio)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            cfg = PipelineConfig(
                video_id="1", source_url="https://www.douyin.com/video/1", source_sha256="x",
                width=320, height=240, duration=2, range_start=0, range_end=2,
                blur_regions=[Rect(20, 20, 80, 60, 0.25, 1.75)],
                subtitle_region=Rect(20, 160, 280, 60), blur_strength=8,
            )
            output = render_video(
                cfg, root,
                [{"start": 0.2, "end": 1.8, "speaker": "SPEAKER_00", "vi": "Kiểm tra phụ đề tiếng Việt."}],
                root / "output/final.mp4",
            )
            probe = ffprobe(output)
            self.assertEqual((probe["width"], probe["height"]), (320, 240))
            self.assertGreater(probe["duration"], 1.8)
            self.assertGreater(output.stat().st_size, 1_000)


if __name__ == "__main__":
    unittest.main()
