"""Offline Mandarin speech recognition, no diarization, LLM or cloud transcription."""

import os
import re
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from .audio_io import HERE, RATE, level


def waveform(path):
    audio, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    x = audio[:, 1 if audio.shape[1] >= 2 else 0]
    if sample_rate != RATE:
        x = resample_poly(x, RATE, sample_rate).astype(np.float32)
    return x


def prepare(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or len(x) < RATE * 0.16 or len(x) > RATE * 13 or not np.isfinite(x).all():
        raise ValueError("语音时长或格式无效")
    x = x - x.mean()
    peak = float(np.max(abs(x)))
    if peak < 0.001:
        return None
    x = x * min(30.0, 0.83 / max(0.0001, peak))
    return np.pad(x, (2000, 3600))


class Mandarin:
    def __init__(self):
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1", USE_TF="0"
        )
        from funasr import AutoModel

        path = Path(
            os.environ.get(
                "VOICE_ASR",
                Path.home()
                / "voice/models/models/iic--speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch/snapshots/master",
            )
        )
        if not (path / "model.pt").is_file():
            raise FileNotFoundError(f"本地中文识别权重不存在，请设置 VOICE_ASR 指向模型目录。{path}")
        self.model = AutoModel(
            model=str(path),
            device="cpu",
            ncpu=4,
            disable_update=True,
            disable_pbar=True,
            hub="ms",
            trust_remote_code=False,
        )

    def transcribe(self, x, *, timing=False):
        start = perf_counter()
        prepared = prepare(x)
        result = (
            self.model.generate(input=prepared, fs=RATE, batch_size=1, cache={})
            if prepared is not None
            else []
        )
        raw = result[0].get("text", "") if result else ""
        text = re.sub(r"\s+", "", raw).strip()
        if not re.search("[\u4e00-\u9fff]", text):
            text = ""
        return dict(
            **({"timestamps": result[0].get("timestamp", [])} if timing and result else {}),
            text=text,
            raw=raw,
            asr_ms=round((perf_counter() - start) * 1000, 1),
            seconds=round(len(x) / RATE, 3),
            rms_dbfs=round(level(x), 2),
        )


if __name__ == "__main__":
    recognizer = Mandarin()
    report = {}
    for p in sorted((HERE / "samples").glob("*.wav")):
        r = recognizer.transcribe(waveform(p))
        print(p.stem, r["text"], r["asr_ms"], flush=True)
        report[p.stem] = r
    (HERE / "reports/synthetic_asr.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


def decode(recognizer, audio, *, timing=False):
    """Keep the raw utterance. Two decodes must agree exactly to authorize motion past aim."""
    from .lexicon import correct

    result = recognizer.transcribe(audio, timing=True) if timing else recognizer.transcribe(audio)
    result["command"] = correct(result["text"])
    result["affirmed"] = False
    from VLA.reader_language import norm, APPROVE

    if norm(result["text"]) in APPROVE and result["seconds"] < 5.5:
        slow = resample_poly(audio, 21, 20).astype(np.float32)
        other = recognizer.transcribe(slow)
        result["approval_check"] = other["text"]
        result["affirmed"] = (
            norm(other["text"]) == norm(result["text"]) and result["text"] == result["command"]
        )
    return result
