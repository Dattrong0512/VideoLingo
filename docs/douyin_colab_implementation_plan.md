# Douyin + VideoLingo Colab extension

## Upstream inspected

Base commit: `814f84eeb98db987510e3558feeb595de2ac328a` (VideoLingo 3.0.3).

Reused without rebuilding:

- `core/_1_ytdlp.py`: yt-dlp conventions and media discovery.
- `core/asr_backend/whisperX_local.py`: local GPU WhisperX transcription, alignment, language detection, word timestamps, and CUDA cleanup.
- `core/asr_backend/audio_preprocess.py`: FFmpeg audio preparation and normalization.
- `core/asr_backend/demucs_vl.py`: Demucs vocal/background separation.
- `core/_10_gen_audio.py`, `core/_11_merge_audio.py`, `core/_12_dub_to_vid.py`: timing/mixing/rendering behavior used as the basis of the Colab adapter.
- `core/_4_2_translate.py`, `core/translate_lines.py`, `core/prompts.py`: batching, terminology/context, and subtitle-preservation ideas used by the Gemini adapter.
- `core/_6_gen_sub.py`, `core/_7_sub_into_vid.py`: timestamp and FFmpeg subtitle-rendering behavior.

## New files

- `colab_app/pipeline.py`: isolated Colab adapter. It adds Drive-by-ID storage, Douyin cache, pyannote diarization, Gemini structured JSON, Qwen3-TTS Vietnamese cloning, speaker/F0 mapping, dependency hashes, ASS rectangle placement, blur filters, preview/final render, and Gradio callbacks.
- `Douyin_VideoLingo_Colab.ipynb`: installs Colab CUDA-compatible dependencies, authenticates Google Drive/Secrets, verifies runtime, and launches the app.
- `tests/test_colab_pipeline.py`: CPU-only tests for URL/ID parsing, cache dependency behavior, rectangle mapping, ASS output, and FFmpeg filter generation.

## Voice backend decision

Default: `beyoru/Qwen3-TTS-12Hz-1.7B-Vi` on the official Apache-2.0 `qwen-tts` runtime. Its model card measures Vietnamese CER and held-out-speaker x-vector cloning, and supplies Colab usage. VideoLingo's GPT-SoVITS documentation limits that path to Chinese/English; CosyVoice does not document Vietnamese in the evaluated model; Fish Speech has a current Vietnamese pronunciation quality risk. `capleaf/viXTTS` was evaluated but its weights use the Coqui Public Model License rather than an OSI open-source license. Edge TTS Vietnamese voices are the per-segment fallback.

## Cache dependency graph

`download -> transcript -> diarization -> gemini -> tts -> mix -> render`

Render geometry (blur/subtitle rectangle) only changes `render`. Voice/reference changes invalidate `tts`, `mix`, and `render`. Gemini model/prompt changes invalidate `gemini` and downstream stages. Every completed stage is recorded in `pipeline_state.json` and uploaded immediately.

## Validation boundary

Pure Python behavior is tested locally. CUDA WhisperX, gated pyannote weights, Gemini quota, Douyin extraction, Qwen3-TTS inference, and NVENC rendering must be smoke-tested by running the notebook on a Colab GPU with the user's Secrets and Drive permissions; no local CPU test can establish those integrations.
