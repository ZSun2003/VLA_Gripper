"""16 kHz ReSpeaker capture. Device identity is checked for every opening."""

import argparse
from collections import deque
import contextlib
from datetime import datetime
import json
from pathlib import Path
import re
import selectors
import subprocess
import time
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 16000
BLOCK = 320
CAL = HERE / "calibration.json"


def device():
    cards = [
        p.parent
        for p in Path("/proc/asound").glob("card[0-9]*/usbid")
        if p.read_text().strip().lower() == "2886:001a"
    ]
    if len(cards) != 1:
        raise RuntimeError("请只连接一台 ReSpeaker XVF3800 的 USB 音频接口")
    stream = (cards[0] / "stream0").read_text().split("Capture:")[-1]
    channels = int(re.search(r"Channels:\s*(\d+)", stream)[1])
    if channels not in (2, 6) or "S16_LE" not in stream or "16000" not in stream:
        raise RuntimeError("当前 USB 音频格式不是受支持的 16 kHz / 16-bit 格式")
    return f"hw:{cards[0].name[4:]},0", channels


def db(v):
    return 20 * np.log10(np.maximum(v, 1.0e-6))


def level(block):
    return float(db(np.sqrt(np.mean(block**2))))


def stats(x):
    w = x[: len(x) // BLOCK * BLOCK].reshape(-1, BLOCK)
    levels = db(np.sqrt(np.mean(w * w, axis=1)))
    return dict(
        peak_dbfs=round(float(db(np.max(abs(x)))), 2),
        rms_dbfs=round(level(x), 2),
        floor_dbfs=round(float(np.median(levels)), 2),
        p90_dbfs=round(float(np.percentile(levels, 90)), 2),
        p95_dbfs=round(float(np.percentile(levels, 95)), 2),
        clipped=int((abs(x) >= 0.999).sum()),
        silent_frames=int(np.sum(levels <= -115)),
        blocks=len(w),
    )


@contextlib.contextmanager
def capture():
    card, n = device()
    proc = subprocess.Popen(
        [
            "arecord",
            "-q",
            "-t",
            "raw",
            "-D",
            card,
            "-f",
            "S16_LE",
            "-r",
            str(RATE),
            "-c",
            str(n),
            "--period-size=320",
            "--buffer-size=3200",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )

    def blocks():
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while True:
                data = bytearray()
                while len(data) < BLOCK * n * 2:
                    if not selector.select(2):
                        raise RuntimeError("麦克风两秒内没有送出样本，请检查 USB 连接")
                    part = proc.stdout.read(BLOCK * n * 2 - len(data))
                    if not part:
                        raise RuntimeError(
                            "无法打开麦克风，检查是否被占用。"
                            + proc.stderr.read().decode(errors="replace")[:200]
                        )
                    data.extend(part)
                yield np.frombuffer(data, "<i2").reshape(-1, n).astype(np.float32) / 32768

    try:
        yield blocks()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdout.close()
        proc.stderr.close()


def sample(seconds, play=None, sink=None, volume=0.17):
    with capture() as feed:
        for _ in range(20):
            next(feed)
        buf = []
        player = None
        try:
            for i in range(round(50 * seconds)):
                if play and i == 40:
                    player = subprocess.Popen(
                        ["pw-play", "--target", str(sink), "--volume", str(volume), str(play)]
                    )
                buf.append(next(feed))
            if player and player.wait(timeout=3):
                raise RuntimeError("板载扬声器没有完成播放")
        finally:
            if player is not None and player.poll() is None:
                player.terminate()
                player.wait()
    return np.concatenate(buf)


def calibrate(seconds=6):
    card, n = device()
    print("正在测量环境底噪，请暂时保持安静。", flush=True)
    begin = time.monotonic()
    data = sample(seconds)
    levels = [stats(x) for x in data.T]
    channel = 1
    floor = levels[channel]["floor_dbfs"]
    if levels[channel]["peak_dbfs"] <= -108 or levels[channel]["clipped"] or floor > -27:
        raise RuntimeError(f"ASR 通道无有效信号或现场过响，请检查静音和设备。{levels}")
    trigger = round(
        float(np.clip(max(floor + 9, min(floor + 14, levels[channel]["p90_dbfs"] + 4)), -66, -38)), 1
    )
    config = dict(
        time=datetime.now().isoformat(timespec="seconds"),
        device=card,
        usb="2886:001a",
        rate=RATE,
        channels=n,
        samples=len(data),
        seconds=seconds,
        measured_seconds=round(time.monotonic() - begin, 3),
        channel=channel,
        noise=levels,
        start_dbfs=trigger,
        end_dbfs=trigger - 3,
        correlation=round(float(np.corrcoef(data.T[:2])[0, 1]), 5) if data[:, 0].std() > 0 else None,
    )
    CAL.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    print(config)


def save(path, data):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as w:
        w.setparams((1, 2, RATE, 0, "NONE", ""))
        w.writeframes((np.clip(data, -1, 0.99996) * 32768).astype("<i2").tobytes())
    dest.chmod(0o600)


def distorted(x):
    """Ignore isolated transients. Reject flat tops or frequent peaks in active audio."""
    hit = np.abs(x) >= 0.998
    if not hit.any():
        return False
    edges = np.diff(np.r_[False, hit, False].astype(np.int8))
    longest = (np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0)).max()
    # Silence at the end should never make a saturated take eligible.
    frames = x[: len(x) // BLOCK * BLOCK].reshape(-1, BLOCK)
    active = int(np.sum(np.mean(frames**2, axis=1) > 1e-4)) * BLOCK
    return bool(longest >= RATE * 0.0015 or hit.sum() > 0.02 * max(BLOCK, active))


def detect(feed, cfg, active=lambda: True, notify=lambda event: None, timeout=18):
    """Discard pre-gate audio, use hysteresis and retain a short pre-roll."""
    before = deque(maxlen=20)
    hits = deque(maxlen=6)
    body = []
    tail_n = max(40, round(50 * cfg.get("pause", 0.8)))
    quiet_n = tail_n + 20
    tail = deque(maxlen=tail_n)
    quiet = deque(maxlen=quiet_n)
    loudest = deque(maxlen=8)
    speech_db = -120.0
    channel = cfg["channel"]
    for i, block in enumerate(feed):
        if not active():
            return None
        if block.shape[1] != cfg["channels"]:
            raise RuntimeError("USB 声道数量发生变化，请重新校准")
        x = block[:, channel]
        rms = level(x)
        loudest.append(rms)
        if len(loudest) == loudest.maxlen:
            speech_db = max(speech_db, float(np.median(loudest)))
        if not body:
            if i >= 50 * timeout:
                return None
            before.append(x)
            hits.append(rms >= cfg["start_dbfs"])
            if sum(hits) >= 4:
                body = list(before)
                notify("speech")
        else:
            body.append(x)
            tail.append(rms < cfg["end_dbfs"])
            quiet.append(rms)
            if len(body) >= 50 * 12:
                raise RuntimeError("连续声音超过 12 秒，本轮已丢弃，请在安静时重说")
            # A raised noise floor after speech can prevent the absolute
            # threshold from ever being crossed. Require a longer quiet gap
            # relative to a sustained syllable, never to a single peak.
            relative = min(-39.0, speech_db - 9.0)
            relaxed = (
                len(quiet) == quiet_n
                and relative > cfg["end_dbfs"]
                and sum(v < relative for v in quiet) >= quiet_n - 6
                and max(list(quiet)[-6:]) < relative
            )
            if relaxed or (len(tail) == tail_n and sum(tail) >= tail_n - 5 and all(list(tail)[-4:])):
                a = np.concatenate(body)
                if distorted(a):
                    raise RuntimeError("声音削波，请稍远离麦克风")
                return a
    return None


def adapt(cfg, warmup):
    """Use 400 ms before the listening cue to allow a temporary change in room noise."""
    measurements = [level(b[:, cfg["channel"]]) for b in warmup]
    floor = float(np.median(measurements))
    # Only raise the trigger above the saved calibration. A single bump must
    # not set the threshold, nor should speech during warmup deafen the mic.
    onset = round(max(cfg["start_dbfs"], min(floor + 9.0, -38.0, cfg["start_dbfs"] + 6.0)), 1)
    return dict(cfg, start_dbfs=onset, end_dbfs=onset - 3.0, recent_floor=round(floor, 2))


def listen(active=lambda: True, notify=lambda event: None, timeout=18, pause=0.8):
    cfg = json.loads(CAL.read_text())
    with capture() as feed:
        for _ in range(6):
            next(feed)
        cfg = adapt(cfg, [next(feed) for _ in range(20)])
        cfg["pause"] = pause
        if not active():
            return None
        notify("listening")
        return detect(feed, cfg, active, notify, timeout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", default=6, type=int, choices=range(3, 21))
    calibrate(parser.parse_args().seconds)
