import re
import threading
import numpy as np
import soundfile as sf
from kokoro import KPipeline

_PIPELINES = {}
_LOCK = threading.Lock()

# Default English voice: 'am_michael' (warm US male), 'am_fenrir' (deep US male),
# 'af_heart' (expressive US female), 'bm_george' (UK male)
EN_VOICE = "am_michael"
ZH_VOICE = "zm_yunxi"

def _get_pipeline(lang_code: str) -> KPipeline:
    if lang_code not in _PIPELINES:
        _PIPELINES[lang_code] = KPipeline(lang_code=lang_code, device="cuda")
    return _PIPELINES[lang_code]

def custom_tts(text: str, save_as: str):
    """Local GPU Kokoro-82M TTS with automatic Mandarin fallback for untranslated text."""
    has_chinese = bool(re.search(r'[\u4e00-\u9fff]', text))
    lang_code = "z" if has_chinese else "a"
    voice = ZH_VOICE if has_chinese else EN_VOICE

    # Thread-safe GPU inference (Kokoro runs ~50x-100x real-time on RTX 5070 Ti)
    with _LOCK:
        pipeline = _get_pipeline(lang_code)
        chunks = [audio for _, _, audio in pipeline(text, voice=voice, speed=1.0)]

    if not chunks:
        raise RuntimeError(f"Kokoro returned empty audio for: {text}")

    full_audio = np.concatenate(chunks)
    sf.write(save_as, full_audio, 24000)
