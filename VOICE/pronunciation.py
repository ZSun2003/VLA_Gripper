"""Context-sensitive readings shared by the local ASR vocabulary and Piper."""

import json
import re
import sys
import unicodedata
from functools import lru_cache
from .audio_io import HERE

sys.path.insert(0, str(HERE / ".deps"))
from pypinyin import lazy_pinyin, Style

TITLES = tuple(e["title"] for e in json.loads((HERE / "sources.json").read_text()).values())


def transcript(text):
    """Keep actual spoken syllables for acoustic timing, before shelf alias expansion."""
    text = text.replace("Ⅱ", "二").replace("Ⅲ", "三")
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\s，。！、,.!?？：:；;·()《》“”‘’\-]", "", text)


# A title span wins over a shorter verb or counter. Keep the original Han text
# for the language model. Numbered pinyin is only used for speech synthesis.
READINGS = [
    (re.escape(title[:-1]) + r"(传)", "zhuan4")
    for title in sorted(TITLES, key=len, reverse=True)
    if title.endswith("传")
] + [
    (r"白夜(行)", "xing2"),
    (r"无人生(还)", "huan2"),
    (r"(传)记", "zhuan4"),
    (r"(?:自|列|小|外|正|评|人物)(传)(?!送|达|给|播|递|来|闻)", "zhuan4"),
    (r"(传)(?=来|达|给|递|送|说|播|授|阅|统|闻|承|下|过|上|奇|出|入|走)", "chuan2"),
    (r"(?:第[一二三四五六七八九十0-9]+|[上下中全分])(卷)", "juan4"),
    (r"(卷)(?=起来|起|走|成|发|曲|纸)", "juan3"),
    (r"(?:从|往|向|由|靠)?[左右](?:边|侧|面|手边|起)?(数)(?!学|理|据|字)", "shu3"),
    (r"(数)(?=一数|第|到|一下|一遍|清楚|出来|过去|书本|书脊|得过来|不清)", "shu3"),
    (r"倒(数)(?=第|[一二三四五六七八九十0-9])", "shu3"),
    (r"(数)(?=学|字|量|理|据|目|值|论)", "shu4"),
    (r"(?:代|函|变函|实变函|系|个|奇|偶|指数函)(数)", "shu4"),
    (r"(?:银|同|一|这|那|哪|[二两三四五六七八九十]|[上下]一|第[0-9]+)(行)(?!走|人|动)", "hang2"),
    (r"(行)(?=业|列|家|距)", "hang2"),
    (r"(行)(?=走|不行|吗|为|动|程|星|李|得通)", "xing2"),
    (r"(?:重|运|进|执|可|飞|发)(行)", "xing2"),
    (r"(还)(?=书|回去|回来|清|债|到|给|原|款)", "huan2"),
    (r"(还)(?=有|没|想|要|是|能|好|真|不|请|可以|在|差|得|需|行)", "hai2"),
    (r"(重)(?=新|来|复|读|试|叠|选|做|说|庆|放)", "chong2"),
    (r"(重)(?=量|心|要|点|物|视|力)", "zhong4"),
    (r"(?:多|轻|沉|很|太|有点)(重)", "zhong4"),
    (r"(?:音|声|器|配)(乐)", "yue4"),
    (r"(乐)(?=器|曲|谱|队|章|理|手)", "yue4"),
    (r"(?:快|娱|欢)(乐)", "le4"),
    (r"(藏)(?=书|起来|品|在)", "cang2"),
    (r"(?:西|青)(藏)", "zang4"),
    (r"(长)(?=篇|短|度|时间|江|城|安)", "chang2"),
    (r"(长)(?=大|高|辈|者)", "zhang3"),
    (r"(?:馆|队|校|家|成)(长)", "zhang3"),
]
RULES = [(re.compile(p), tone) for p, tone in READINGS]


@lru_cache(maxsize=2048)
def overrides(text):
    result = {}
    for pattern, tone in RULES:
        for match in pattern.finditer(text):
            result.setdefault(match.start(1), tone)
    return tuple(sorted(result.items()))


@lru_cache(maxsize=2048)
def pronunciation(text):
    sounds = lazy_pinyin(
        text, style=Style.TONE3, errors=lambda s: list(s), neutral_tone_with_five=True
    )
    if len(sounds) != len(text):
        raise ValueError("拼音与汉字没有对齐")
    for pos, tone in overrides(text):
        sounds[pos] = tone
    return tuple(sounds)


def spoken(text):
    # eSpeak's Mandarin front end accepts inline numbered syllables.
    parts = list(text)
    for pos, sound in overrides(text):
        parts[pos] = sound
    return "".join(parts)
