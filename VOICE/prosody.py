"""Local alignment statistics and bounded second-pass decoding of explicit shelf requests."""

import re
import shutil
import subprocess

import numpy as np
from scipy.ndimage import uniform_filter1d

from .audio_io import RATE, HERE
from .lexicon import syllables
from .pronunciation import transcript

# Entities in the shelf vocabulary. Their timings and gain are measured per speaker.
NAMES = tuple(
    "富兰克林 丘吉尔 马克思 李鸿章 鲁迅 特斯拉 爱因斯坦 贝多芬 巴黎 安娜卡列尼娜 米开朗琪罗 欧也妮葛朗台 托尔斯泰 毛泽东 普希金 契诃夫 福尔摩斯 斯泰尔斯 泰晤士 希腊 罗马 中国 邦斯".split()
)
PREFIX = "帮我拿一下"


def boundaries(x):
    """Speech limits in samples, excluding start and end padding."""
    n = RATE // 100
    db = 10 * np.log10(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1) + 1e-11)
    gate = max(-42.0, np.percentile(db, 93) - 26)
    active = np.flatnonzero(np.convolve((db > gate).astype(int), np.ones(5), mode="same") >= 3)
    return (int(active[0]) * n, int(active[-1] + 1) * n) if len(active) else (0, len(x))


def alignment(x, verified, times):
    """Use position-matched syllable times. Never treat trailing silence as a syllable."""
    s = transcript(verified)
    if not times or len(times) != len(s) or not s.isalpha():
        return {}
    ts = np.asarray(times, float)
    if ts.shape != (len(s), 2) or not np.isfinite(ts).all() or (np.diff(ts[:, 0]) <= 0).any():
        return {}
    ts = ts - 125.0  # speech.prepare adds 2000 samples at 16 kHz.
    first, last = boundaries(x)
    ts[-1, 1] = min(ts[-1, 1], last * 1000 / RATE)
    if ts[-1, 1] <= ts[-1, 0] or ts[0, 0] < -100:
        return {}
    py = syllables(s)
    if len(py) != len(s):
        return {}
    gaps = [[], []]
    for i in range(len(s) - 1):
        repeat = s[i] == s[i + 1] or py[i] == py[i + 1]
        gaps[int(repeat)].append(max(0.0, ts[i + 1, 0] - ts[i, 1]))
    row = dict(repeat=gaps[1], ordinary=gaps[0])
    if s.startswith(PREFIX):
        name = next((n for n in NAMES if s[len(PREFIX) :].startswith(n)), None)
        if name:
            j = len(PREFIX)
            k = j + len(name) - 1
            rate0 = j * 1000 / (ts[j, 0] - ts[0, 0])
            rate1 = len(name) * 1000 / (ts[k, 1] - ts[j, 0])

            def volume(i):
                u, v = np.int64(np.maximum(ts[i, :], 0) * RATE / 1000)
                return 10 * np.log10(np.mean(x[u:v] ** 2) + 1e-11) if v > u else np.nan

            change = volume(k) - volume(j)
            if 2 < rate0 < 10 and 2 < rate1 < 10 and np.isfinite(change):
                row.update(before=rate0, name=rate1, change=change)
    return row


def fit(rows):
    rows = [r for r in rows if r]
    names = [r for r in rows if "name" in r]
    data = {"aligned": len(rows), "names": len(names)}
    if len(names) >= 4:
        ratio = np.array([r["name"] / r["before"] for r in names])
        drop = np.array([r["change"] for r in names])
        data.update(
            prefix_cps=round(float(np.median([r["before"] for r in names])), 2),
            name_cps=round(float(np.median([r["name"] for r in names])), 2),
            faster=int((ratio > 1).sum()),
            weaker=int((drop < 0).sum()),
            median_speed_ratio=round(float(np.median(ratio)), 3),
            median_end_db=round(float(np.median(drop)), 2),
            # Correct only the faster/softer end of the distribution on a retry.
            tempo=round(float(np.clip(1 / np.percentile(ratio, 80), 0.85, 1)) * 20) / 20,
            gain_db=round(float(np.clip(-np.percentile(drop, 25), 0, 6)), 2),
        )
    for key in ("repeat", "ordinary"):
        g = [v for r in rows for v in r[key]]
        data[key] = dict(
            pairs=len(g),
            over_100ms=sum(int(v >= 100) for v in g),
            p95_ms=round(float(np.percentile(g, 95)), 1) if g else 0.0,
            max_ms=int(max(g, default=0)),
        )
    return data


def retry_audio(x, style):
    """Keep short inter-syllable gaps. Boost weak voiced endings without raising room noise."""
    start, end = boundaries(x)
    y = x.astype(np.float32, copy=True)
    ramp = np.clip((np.arange(len(y)) - start) / max(1, end - start), 0, 1)
    p = uniform_filter1d(y.astype(float) ** 2, RATE // 12)
    db = 10 * np.log10(np.maximum(p, 1e-11))
    target = np.percentile(db[start:end], 75)
    gain = np.clip(target - db, 0, style.get("gain_db", 0)) * np.clip((db + 43) / 10, 0, 1) * ramp
    y *= 10 ** (gain / 20)
    y /= max(1.0, float(np.max(np.abs(y))) / 0.97)
    tempo = style.get("tempo", 1.0)
    ff = HERE.parent / "ROS2/.pixi/envs/default/bin/ffmpeg"
    ff = str(ff) if ff.is_file() else shutil.which("ffmpeg")
    if ff and 0.82 <= tempo < 0.995 and len(y) / tempo < RATE * 12.9:
        try:
            out = subprocess.run(
                [
                    ff,
                    "-v",
                    "error",
                    "-f",
                    "f32le",
                    "-ar",
                    str(RATE),
                    "-ac",
                    "1",
                    "-i",
                    "pipe:0",
                    "-af",
                    f"atempo={tempo}",
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                input=y.tobytes(),
                capture_output=True,
                check=True,
                timeout=3,
            )
            z = np.frombuffer(out.stdout, "<f4")
            if len(z) >= len(y) * 0.9 and np.isfinite(z).all():
                return z
        except (OSError, subprocess.SubprocessError):
            pass
    return y


# A candidate must occupy a complete argument of a book request. Never edit
# filler, referential, question, negation, approval or movement clauses here.
REQUEST = re.compile(
    r"(?:麻烦你|麻烦|请你|请)?(?:帮我|给我|替我)?(?:拿一下|拿下|取一下|借一下|想看|我想看|拿|取|找|借|把|读)(?:那本|一本|这本|下)?([一-鿿]{3,14}?)(?:拿下来|拿过来|传给我|给我|递给我|看看|这本书|那本书|吧)?"
)


def near_title(seen, target, stable=False):
    if len(seen) != len(target) or not 3 <= len(seen) <= 14:
        return False
    a, b = list(syllables(seen)), list(syllables(target))
    if len(a) != len(b) or len(a) != len(seen):
        return False
    if seen.endswith("传") and target.endswith("传"):
        a[-1] = b[-1]
    diffs = [(u, v) for u, v in zip(a, b) if u != v]
    if not diffs:
        return True
    if len(diffs) != 1 or sum(u == v for u, v in zip(seen, target)) < max(2, len(seen) // 2):
        return False
    u, v = diffs[0]
    if stable:
        # Stable alternate transcription of a long name. Accept a single
        # initial confusion only, not a different proper name with a similar spelling.
        return (
            len(target) >= 5
            and any(n in target for n in NAMES)
            and u[1:] == v[1:]
            and {u[0], v[0]} in ({"q", "j"}, {"c", "z"}, {"t", "d"}, {"p", "b"})
        )
    return (
        u[0] == v[0]
        or u[1:] == v[1:]
        or (len(seen) == 3 and u[1:].removesuffix("g") == v[1:].removesuffix("g"))
    )


def compressed_name(word, title):
    """A lost syllable can trigger a retry, but cannot by itself select a book."""
    if not any(n in title for n in NAMES) or len(title) < 4 or len(word) < 3:
        return False
    a, b = syllables(word), syllables(title)
    if len(a) == len(b):
        return (
            len(a) >= 6 and a[0] == b[0] and a[-1] == b[-1] and sum(x != y for x, y in zip(a, b)) <= 2
        )
    return (
        len(a) + 1 == len(b)
        and word[0] == title[0]
        and word[-1] == title[-1]
        and any(
            sum(x != y for x, y in zip(a[1:-1], b[1:i] + b[i + 1 : -1])) <= 1
            for i in range(1, len(b) - 1)
        )
    )


def shortlist(text, titles):
    m = REQUEST.fullmatch(text)
    if not m:
        return None
    word = m[1]
    candidates = [t for t in titles if near_title(word, t) or compressed_name(word, t)]
    if len(candidates) != 1:
        return None
    return text[: m.start(1)], word, text[m.end(1) :], candidates[0]


def resolve(match, second):
    prefix, word, suffix, target = match
    if not second.startswith(prefix) or not second.endswith(suffix):
        return None
    again = second[len(prefix) : len(second) - len(suffix)]
    if (
        again == target
        or (len(target) >= 4 and syllables(again) == syllables(target))
        or (near_title(word, target) and len(target) >= 4 and near_title(again, target, stable=True))
    ):
        return prefix + target + suffix
    return None


def echo_candidates(s):
    """Only an extra copy in a run of three similar syllables may be removed."""
    py = syllables(s)
    return {
        s[:i] + s[i + 1 :]
        for i in range(1, len(py) - 1)
        if py[i - 1] == py[i] == py[i + 1]
        and s[i] in (s[i - 1], s[i + 1])
        and s[i] not in "零一二三四五六七八九十百千万上下左右"
    }


def title_echo(text, titles):
    """Only propose removing a duplicated fragment if one complete book argument remains."""
    match = REQUEST.fullmatch(text)
    if not match or match[1] in titles:
        return set()
    word = match[1]
    candidates = set()
    for i in range(len(word)):
        for width in range(1, 4):
            block = word[i : i + width]
            if len(block) != width or word[i + width : i + 2 * width] != block:
                continue
            if re.search("[零一二三四五六七八九十百千万上下左右第卷部]", block):
                continue
            name = word[:i] + word[i + width :]
            if name in titles and len(name) >= 3:
                candidates.add(text[: match.start(1)] + name + text[match.end(1) :])
    return candidates if len(candidates) == 1 else set()


def compact_gap(x, style, *, ordinary=False):
    """Shorten an abnormally long internal silence on a *copy* for ASR consensus."""
    stats = style.get("ordinary" if ordinary else "repeat", {})
    if stats.get("pairs", 0) < 4:
        return None
    n = RATE // 100
    frames = x[: len(x) // n * n].reshape(-1, n)
    db = 10 * np.log10((frames**2).mean(1) + 1e-11)
    quiet = db < min(-40.0, np.percentile(db, 90) - 26)
    edges = np.diff(np.r_[False, quiet, False].astype(np.int8))
    keep = int(np.clip(round(stats["p95_ms"] / 10), 12, 30))
    y = x
    for a, b in reversed(list(zip(np.where(edges == 1)[0], np.where(edges == -1)[0]))):
        if a < 10 or b >= len(frames) - 10 or b - a < max(35, keep + 10):
            continue
        if max(db[:a]) < -32 or max(db[b:]) < -32:
            continue
        y = np.concatenate((y[: (a + keep // 2) * n], y[(b - keep // 2) * n :]))
    return y if y is not x else None
