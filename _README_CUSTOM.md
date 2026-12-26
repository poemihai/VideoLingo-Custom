VideoLingo — High-Speed Long-Video Dubbing Setup

Custom-tuned local pipeline optimized for 16 GB NVIDIA GPUs (RTX 5070 Ti / CUDA 12.8) and multi-hour Chinese-to-English dubbing (2h–56h+ videos).

Helper Scripts Included

• Start_VideoLingo.bat — Starts ollama serve silently in the background (if not already running) and launches the VideoLingo web UI via .venv.
• Save_Finished_Dub.bat — Detects the original video title in output\, creates Finished_Dubs\<Video Title>\, and copies output_dub.mp4, dub.srt, and dub_src.srt so subsequent runs never overwrite completed videos.
• Setup_New_PC.bat — Rebuilds .venv (Python 3.12 + CUDA 12.8 PyTorch), installs whisperx and kokoro, links deno.exe, and builds the qwen3-8b-fast Ollama model on any new Windows PC.

Custom Pipeline Optimizations Applied

1. YouTube Download (core/_1_ytdlp.py)
	• Uses concurrent_fragment_downloads: 16 + http_chunk_size: 10485760 + deno JS challenge solving for full 1 Gbps download speeds.
	• Prefers native bestvideo[ext=mp4]+bestaudio[ext=m4a] so FFmpeg merges streams via lossless copy (-c copy) in seconds without re-encoding Opus audio.
2. Transcription & Alignment (core/asr_backend/whisperX_local.py & audio_preprocess.py)
	• split_audio() uses windowed FFmpeg slices (-ss / -t) instead of decoding entire multi-hour audio files into RAM (~3 seconds vs. 10+ minutes).
	• Caches Belle-whisper-large-v3-zh-punct-fasterwhisper and wav2vec2 models in VRAM across all segments (batch_size=32).
	• runtime_libraries.py skips protected Windows PATH folders (PermissionError guard).
3. Local LLM Translation (config.yaml + Ollama qwen3-8b-fast)
	• Custom Ollama model (qwen3:8b-q8_0 with SYSTEM "/no_think") eliminates reasoning-token overhead.
	• Configured with reflect_translate: false, max_workers: 6, max_split_length: 20, and translation_style: 'concise, short sentences'.
4. Local GPU Voice Synthesis (core/tts_backend/custom_tts.py)
	• Uses Kokoro-82M on CUDA (am_michael for English, automatic fallback to zm_yunxi if any Chinese characters remain).
	• Runs ~60x–100x real-time locally with zero cloud rate limits.
5. Parallel Speed Stretch & Timeline-Locked Audio Merge (core/_10_gen_audio.py & _11_merge_audio.py)
	• _10_gen_audio.py runs FFmpeg atempo across 16 parallel CPU threads (ThreadPoolExecutor) and disables Step 5 end-of-sentence truncation (speed_factor.max: 1.75).
	• _11_merge_audio.py joins raw 16 kHz PCM bytes in a single pass (~3 seconds total) and anchors every clip to its exact start_time byte offset (+0.3s grace buffer) so audio and subtitles stay locked in sync with zero cumulative drift.
	• demucs: false and burn_subtitles: false keep the final mux (-c:v copy) fast and free of background vocal-separation artifacts.

Moving to Another Windows PC

1. Copy the entire VideoLingo folder (excluding .venv and output\audio\tmp if saving space) to the new PC.
2. Double-click Setup_New_PC.bat inside the VideoLingo folder to rebuild .venv, dependencies, and qwen3-8b-fast.
3. (Optional) Copy %USERPROFILE%\.cache\huggingface\hub from the old PC to skip re-downloading the ~4.5 GB WhisperX and Kokoro model weights.
4. Double-click Start_VideoLingo.bat to run.