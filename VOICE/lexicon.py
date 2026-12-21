"""Resolve homophones only in book references, never infer consent from similar sounds."""

import json
import re
from functools import lru_cache
from collections import defaultdict
from .audio_io import HERE

from .pronunciation import pronunciation, TITLES


@lru_cache(maxsize=1024)
def syllables(s):
    return tuple(
        re.sub(r"[1-5]$", "", tone) if tone[0].isalpha() else tone for tone in pronunciation(s)
    )


def terms():
    names = [e["title"] for e in json.loads((HERE / "sources.json").read_text()).values()]
    # Keep old pronunciations recognizable for the dialogue rejection guard.
    # These are never added to TITLES, the live shelf, or the template bank.
    retired = [e["old"] for e in json.loads((HERE / "title_changes.json").read_text()).values()]
    labels = names + retired + [
        "书架",
        "书柜",
        "本书",
        "色书",
        "借本书",
        "推理迷",
        "推理类",
        "推理小说",
        "传记类",
        "人物传记",
        "科幻类",
        "科幻小说",
        "适合",
        "的书",
        "挑本",
        "悬疑",
        "侦探",
        "最上层",
        "最下层",
        "上层",
        "下层",
        "中层",
        "从左数",
        "从右数",
        "往左移",
        "往右移",
        "向左移",
        "向右移",
        "倒数第二本",
        "左边",
        "右边",
        "蓝色",
        "紫色",
        "绿色",
        "橙色",
        "红色",
        "白色",
        "青色",
        "黄色",
    ]
    mapping = defaultdict(set)
    for text in labels:
        if len(text) >= 2 and all("\u4e00" <= c <= "\u9fff" for c in text):
            key = syllables(text)
            mapping[key].add(text)
            if text.endswith("传") and text in names:
                mapping[key[:-1] + ("chuan",)].add(text)
    return {k: next(iter(v)) for k, v in mapping.items() if len(v) == 1}


WORDS = terms()
LENGTHS = sorted(set(map(len, WORDS)), reverse=True)


def correct(text):
    if not text or any(
        k in text.replace("有没有", "").replace("不错", "").replace("能不能", "")
        for k in ("确认", "不", "没", "别", "取消", "等一", "批准", "就这", "拿吧")
    ):
        return text
    text = re.sub(r"(?:二[零〇][零〇][一eE]|两千零一|二千零一)年?(?=太空漫游)", "2001", text)
    text = re.sub(r"毛泽东选[吉级籍辑](?=第?[一二三四五1-5])", "毛泽东选集", text)
    # Paraformer may render 体 as the Latin letter T. Require an explicit
    # matching volume AND subtitle so a single letter cannot select a book.
    text = re.sub(
        r"三[tT](?=(?:第?[二2](?:部|卷)?黑暗森林|第?[三3](?:部|卷)?死神永生))", "三体", text
    )
    text = re.sub(r"三体(?:二|第二部|2|第二卷)(?=黑暗森林)", "三体Ⅱ", text)
    text = re.sub(r"三体(?:三|第三部|3|第三卷)(?=死神永生)", "三体Ⅲ", text)
    text = re.sub(
        r"((?:资本论|毛选|毛泽东选集|毛泽东文集)第)([1-9])(?=卷)",
        lambda m: m[1] + "一二三四五六七八九"[int(m[2]) - 1],
        text,
    )
    if re.search("一本|那本|这本|借本|找本|挑本|拿本|读本|人物", text) and not re.search(
        "专辑歌|音乐|播放|唱片|专机航", text
    ):
        text = re.sub(r"(?:专辑|转记|撰记)(?=类|作品|看看|下来|$)", "传记", text)
    if "图书馆" in text:
        text = text.replace("还树", "还书")
    text = re.sub(
        r"((?:资本论|毛选|毛泽东选集|毛泽东文集)第[一二三四五六七八九十0-9]+)[军捐眷券娟]",
        r"\1卷",
        text,
    )
    out = []
    py = syllables(text)
    i = 0
    while i < len(text):
        for n in LENGTHS:
            if i + n > len(text):
                continue
            token = WORDS.get(py[i : i + n])
            if token in {"本书", "色书", "的书"} and text[i + n - 1 : i + n + 1] in {
                "数学",
                "数理",
                "数据",
                "数值",
                "数量",
                "数字",
                "数论",
                "数目",
            }:
                continue
            if token and token.endswith("传") and text[i : i + n] != token:
                if text[i : i + n - 1] != token[:-1] and not re.search(
                    "书|拿|取|看|读|借|那本|这本", text
                ):
                    continue
            if token == "传记类" and (
                "音乐" in text or "播放" in text or not re.search("本|书|作品|读", text)
            ):
                continue
            if token and (
                n >= 3
                or token[0] == text[i]
                or token[-1] == text[i + n - 1]
                or token in ("书架", "书柜")
                or (token == "适合" and text[:i].endswith(("有", "没有", "推荐", "一本")))
                or (token == "的书" and i + n == len(text) and "有" in text)
            ):
                out.append(token)
                i += n
                break
        else:
            out.append(text[i])
            i += 1
    corrected = "".join(out)
    if re.search("书|那本|这本|把|帮我", corrected):
        corrected = (
            re.sub(r"船(?=给我|过来|给他|给她)", "传", corrected)
            if any(name in corrected for name in TITLES)
            else corrected
        )
    if re.search(r"书架|书柜|那本|这本|推荐|拿|找|蓝色|红色|绿色", corrected):
        corrected = re.sub(r"(?<=[色本的])(?:树|数|术)(?=$|拿下|给我|吧)", "书", corrected)
    return corrected
