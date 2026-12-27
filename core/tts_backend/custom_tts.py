import re
import threading
import numpy as np
import soundfile as sf
from kokoro import KPipeline

_PIPELINES = {}
_VOICE_CACHE = {}
_LOCK = threading.Lock()

ZH_VOICE = "zm_yunxi"

def _get_pipeline(lang_code: str) -> KPipeline:
    if lang_code not in _PIPELINES:
        _PIPELINES[lang_code] = KPipeline(lang_code=lang_code, device="cuda")
    return _PIPELINES[lang_code]

def _get_en_voice(pipeline: KPipeline):
    if "en_storyteller" not in _VOICE_CACHE:
        v_michael = pipeline.load_single_voice("am_michael")
        v_fenrir = pipeline.load_single_voice("am_fenrir")
        _VOICE_CACHE["en_storyteller"] = 0.5 * v_michael + 0.5 * v_fenrir
    return _VOICE_CACHE["en_storyteller"]

def _format_for_storytelling(text: str) -> str:
    text = text.replace("—", ", ").replace(";", ",")
    return text.strip()

def custom_tts(text: str, save_as: str):
    """Local GPU Kokoro-82M TTS with 50/50 am_michael + am_fenrir storytelling blend."""
    has_chinese = bool(re.search(r'[\u4e00-\u9fff]', text))
    lang_code = "z" if has_chinese else "a"
    spoken_text = text if has_chinese else _format_for_storytelling(text)

    with _LOCK:
        pipeline = _get_pipeline(lang_code)
        voice = ZH_VOICE if has_chinese else _get_en_voice(pipeline)
        chunks = [audio for _, _, audio in pipeline(spoken_text, voice=voice, speed=1.10)]

    if not chunks:
        raise RuntimeError(f"Kokoro returned empty audio for: {text}")

    full_audio = np.concatenate(chunks)
    sf.write(save_as, full_audio, 24000)
