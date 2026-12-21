"""Local supervised speaker, pause and vocabulary adaptation. No identity or approval decisions."""

from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
import re
import tempfile
from pathlib import Path
import numpy as np
from .audio_io import HERE, RATE, BLOCK, distorted
from . import prosody
from .lexicon import correct
from .patterns import pattern, distance
from .pronunciation import TITLES, pronunciation, transcript
from .speech import waveform
from .curriculum import as_spoken, PROMPTS
from VLA.reader_language import norm, APPROVE, CANCEL, direction

HOME = HERE / "recordings"
PROTECT = re.compile(
    r"确认|就这|就是|同意|批准|没错|不|没有|别|停|等|取消|取回|重置|往[左右]|抓取|拿吧|拿了|否认|拒绝|放弃|算了|没说|先缓"
)
TITLE_FORMS = {as_spoken(t) for t in TITLES}
TITLE_FORMS.update(
    t.replace("毛泽东选集", "毛选") for t in tuple(TITLE_FORMS) if t.startswith("毛泽东选集")
)
for title in tuple(TITLE_FORMS):
    if title == "三体":
        TITLE_FORMS.add("三体第一部")
    elif title.startswith(("三体二", "三体三")):
        TITLE_FORMS.update(("三体第" + title[2] + "部" + title[3:], title[3:]))
WORDS = sorted(
    TITLE_FORMS | {"人物传记", "传记类", "推理小说", "推理迷", "白夜行", "科幻小说", "推理悬疑"},
    key=len,
    reverse=True,
)
WORD_SPANS = re.compile("|".join(map(re.escape, WORDS)))


def atomic(path, data):
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
    os.replace(f.name, path)


def protected(t):
    t = norm(t)
    return not t or t in APPROVE or t in CANCEL or direction(t) or PROTECT.search(t)


def pauses(x):
    # Estimate internal gaps only, excluding pre-roll and the terminal silence.
    frames = x[: len(x) // BLOCK * BLOCK].reshape(-1, BLOCK)
    db = 10 * np.log10((frames**2).mean(axis=1) + 1e-11)
    low, hi = np.percentile(db, [15, 95])
    gate = min(hi - 5, max(low + 6, hi - 21))
    indices = np.flatnonzero(np.convolve((db > gate).astype(int), np.ones(5), mode="same") >= 3)
    if not len(indices) or hi - low < 7:
        return dict(gaps=[], speech=0, span=0, contrast=round(float(hi - low), 1))
    return dict(
        gaps=[round(float(g - 1) * 0.02, 3) for g in np.diff(indices) if g >= 10],
        speech=round(len(indices) * 0.02, 3),
        span=round(float(indices[-1] - indices[0] + 1) * 0.02, 3),
        contrast=round(float(hi - low), 1),
    )


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


@lru_cache(maxsize=1)
def encoder():
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", MODELSCOPE_OFFLINE="1", USE_TF="0"
    )
    from funasr import AutoModel

    folder = Path(
        os.environ.get(
            "VOICE_SPEAKER",
            Path.home()
            / "voice/models/models/iic--speech_campplus_sv_zh-cn_16k-common/snapshots/master",
        )
    )
    if not (folder / "campplus_cn_common.bin").is_file():
        raise RuntimeError("本地 CAM++ 声纹权重缺失")
    return AutoModel(
        model=str(folder),
        device="cpu",
        ncpu=3,
        disable_update=True,
        disable_pbar=True,
        hub="ms",
        trust_remote_code=False,
    )


def embed(x):
    db = 10 * np.log10((x[: len(x) // BLOCK * BLOCK].reshape(-1, BLOCK) ** 2).mean(1) + 1e-11)
    i = np.flatnonzero(db > np.percentile(db, 94) - 22)
    if len(i):
        x = x[max(0, i[0] - 6) * BLOCK : (i[-1] + 7) * BLOCK]
    y = encoder().generate(input=x.astype(np.float32), fs=RATE, batch_size=1, cache={})[0][
        "spk_embedding"
    ]
    v = y.detach().float().cpu().numpy().ravel()
    if len(v) != 192 or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-6:
        raise ValueError("无有效声线特征，建议重录")
    return unit(v)


def pair(raw, verified):
    a, b = transcript(raw), transcript(verified)
    if protected(a) or protected(b) or len(a) != len(b) or a == b:
        return None
    hits = WORD_SPANS.findall(b)
    if len(hits) != 1:
        return None
    word = hits[0]
    start = b.index(word)
    seen = a[start : start + len(word)]
    if (
        seen == word
        or seen in WORDS
        or a[:start] != b[:start]
        or a[start + len(word) :] != b[start + len(word) :]
        or len(word) < 3
        or not re.fullmatch("[一-鿿]+", seen)
        or protected(seen)
        or re.findall(r"[零一二三四五六七八九十]", seen)
        != re.findall(r"[零一二三四五六七八九十]", word)
    ):
        return None
    # A verified word is learned only when the rest of both utterances is identical.
    if sum(u == v for u, v in zip(seen, word)) < max(1, len(word) // 2):
        return None
    return seen, word


def archive(folder):
    files = {}
    records = []
    if folder.exists():
        for p in sorted(folder.glob("*/manifest.jsonl")):
            if p.is_symlink() or p.parent.is_symlink():
                continue
            for line in p.read_text().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                name = item.get("file", "")
                if not re.fullmatch(r"[0-9_]+\.wav", name):
                    continue
                dest = p.parent / name
                if not dest.is_file() or dest.is_symlink():
                    continue
                i = item["index"]
                if not 0 <= i < len(PROMPTS) or PROMPTS[i] != item["prompt"]:
                    continue
                key = p.parent.name + "__" + name
                files[key] = dest
                records.append(dict(item, file=key))
    return files, records


class Personal:
    def __init__(self, folder=HOME):
        self.folder = folder
        self.path = folder / "personal.json"
        self.notes = folder / "checked.json"
        self.labels = json.loads(self.notes.read_text()) if self.notes.is_file() else {}
        self.profile = json.loads(self.path.read_text()) if self.path.exists() else {}

    def describe(self):
        return dict(
            count=len(self.labels),
            trained=self.profile.get("trained", 0),
            tail=self.profile.get("tail", 0.8),
            learned=len(self.profile.get("rules", {})),
            patterns=len(self.profile.get("templates", [])),
            prosody=self.profile.get("prosody", {}),
            dirty=bool(self.labels and not self.profile),
        )

    def mark(self, key, text):
        if not isinstance(text, str) or len(text) > 160:
            raise ValueError("请填写实际说出的短句")
        if text.strip():
            if not re.search("[一-鿿]", text):
                raise ValueError("请填写中文内容")
            self.labels[key] = text.strip()
        else:
            self.labels.pop(key, None)
        self.profile = {}
        atomic(self.path, {})
        atomic(self.notes, self.labels)

    def train(self, progress=lambda *a: None, *, exclude=(), save=True):
        files, records = archive(self.folder)
        chosen = [r for r in records if r["file"] in self.labels and r["file"] not in exclude]
        cache = self.folder / "alignment.json"
        times = json.loads(cache.read_text()) if cache.is_file() else {}
        if len(chosen) < 3:
            raise ValueError("请先核对至少三句较长、清晰的录音。")
        examples = []
        for j, item in enumerate(chosen):
            progress(j + 1, len(chosen))
            x = waveform(files[item["file"]])
            info = pauses(x)
            if info["speech"] < 0.5 or info["contrast"] < 8 or distorted(x):
                continue
            verified = self.labels[item["file"]]
            label = transcript(verified)
            # Match only explicit book requests with one title and no consent or control language.
            template = None
            if (
                not protected(label)
                and len(label) <= 30
                and re.search("拿|想看|取|借|给我|挑|找|想读|推荐", label)
                and len(WORD_SPANS.findall(label)) == 1
            ):
                sound = pattern(x)
                if sound:
                    template = dict(text=label, sound=sound)
            info["alignment"] = prosody.alignment(
                x, verified, item.get("timestamps", times.get(item["file"]))
            )
            examples.append((embed(x), info, pair(item["text"], verified), len(label), template))
        if len(examples) < 3:
            raise ValueError("可用语音不足。请再录几句较长的句子，避免噪声和削波。")
        vectors = np.stack([m[0] for m in examples])
        center = unit(vectors.mean(axis=0))
        similarities = vectors @ center
        keep = similarities >= max(0.32, float(np.median(similarities)) - 0.28)
        if int(keep.sum()) < 3:
            raise ValueError("几句声音差异较大，请在同一位置再录三句。")
        center = unit(vectors[keep].mean(axis=0))
        cutoff = float(np.clip(np.percentile(vectors[keep] @ center, 10) - 0.24, 0.42, 0.72))
        gaps = []
        replacements = defaultdict(Counter)
        rates = []
        templates = []
        rows = []
        for accept, (_, info, p, n, template) in zip(keep, examples):
            if not accept:
                continue
            if template:
                templates.append(template)
            rows.append(info["alignment"])
            gaps.extend(info["gaps"])
            rates.append(n / info["span"])
            if p:
                replacements[p[0]][p[1]] += 1
        rules = {
            k: next(iter(v)) for k, v in replacements.items() if len(v) == 1 and sum(v.values()) >= 2
        }
        style = prosody.fit(rows)
        # Guard long hesitations and add the measured reserve at repeated sounds.
        tail = max((np.percentile(gaps, 95) if gaps else 0.5) + 0.42, max(gaps, default=0) + 0.4)
        if style["repeat"]["pairs"] >= 4:
            tail = max(tail, 1.0 + style["repeat"]["max_ms"] / 1000)
        tail = round(float(np.clip(tail, 0.9, 2.35)), 2)
        profile = dict(
            trained=int(keep.sum()),
            tail=tail,
            center=center.tolist(),
            min_similarity=round(cutoff, 4),
            rules=rules,
            templates=templates,
            internal_pauses=len(gaps),
            rate=round(float(np.median(rates)), 2),
            prosody=style,
        )
        if save:
            atomic(self.path, profile)
        self.profile = profile
        return self.describe()

    def apply(self, x, result, recognizer=None):
        if not self.profile or result.get("affirmed") or protected(result["text"]):
            return result
        if len(x) < RATE * 0.8:
            return result
        sim = float(embed(x) @ np.asarray(self.profile["center"]))
        result["personal_match"] = bool(sim >= self.profile["min_similarity"])
        if not result["personal_match"]:
            return result
        text = result["command"]
        if protected(text):
            return result
        style = self.profile.get("prosody", {})
        if recognizer is not None and style:
            echoes = prosody.echo_candidates(text)
            repeated = prosody.title_echo(text, TITLE_FORMS)
            # Apply the learned between-word pause when the book itself
            # contains no repeat. Preserve genuine repeats and all numbers.
            y = prosody.compact_gap(x, style, ordinary=bool(repeated)) if echoes or repeated else None
            if y is not None:
                second = recognizer.transcribe(y)
                result["asr_ms"] = round(result.get("asr_ms", 0) + second.get("asr_ms", 0), 1)
                result["gap_retry"] = second["text"]
                if protected(second["text"]):
                    return result
                candidate = correct(second["text"])
                if candidate in (echoes | repeated) and not protected(candidate):
                    result.update(command=candidate, learned=True, source="repeat_retry")
                    return result
        if any(t in text for t in WORDS):
            return result
        if recognizer is not None and style.get("names", 0) >= 4:
            match = prosody.shortlist(text, [as_spoken(t) for t in TITLES])
            if match is not None:
                second = recognizer.transcribe(prosody.retry_audio(x, style))
                result["asr_ms"] = round(result.get("asr_ms", 0) + second.get("asr_ms", 0), 1)
                result["retry"] = second["text"]
                if protected(second["text"]):
                    return result
                check = correct(second["text"])
                if any(w in check and w != match[-1] for w in WORDS):
                    return result
                command = prosody.resolve(match, check)
                if command and not protected(command):
                    result.update(command=command, learned=True, source="name_retry")
                    return result
        # Require an exact match outside the misrecognized book span. Exclude
        # user control phrases and known titles even if they sound similar.
        nearest = {}
        sound = None
        for template in self.profile.get("templates", []):
            item = template["text"]
            evidence = pair(text, item)
            if not evidence:
                continue
            if sound is None:
                sound = pattern(x)
            gap = distance(sound, template["sound"])
            nearest[item] = min(gap, nearest.get(item, float("inf")))
        if nearest:
            ranked = sorted(nearest, key=nearest.get)
            if nearest[ranked[0]] < 0.49 and (
                len(ranked) == 1 or nearest[ranked[1]] - nearest[ranked[0]] > 0.18
            ):
                result.update(command=ranked[0], learned=True, source="acoustic_template")
                return result
        for old, new in self.profile["rules"].items():
            if (
                text.count(old) != 1
                or new not in WORDS
                or not re.search("书|帮我|想看|拿|读|取|借|本|递|推荐", text)
            ):
                continue
            candidate = text.replace(old, new, 1)
            if not protected(candidate) and not any(t in text for t in WORDS):
                result["command"] = candidate
                result["learned"] = True
                result["source"] = "reviewed_lexicon"
                break
        return result


def annotation(text):
    # The user can check the syllable readings against their recording.
    return " ".join(pronunciation(transcript(text)))
